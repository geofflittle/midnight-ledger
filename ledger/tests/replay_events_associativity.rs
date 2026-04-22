// This file is part of midnight-ledger.
// Copyright (C) Midnight Foundation
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License");
// You may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//! Regression test for `DustLocalState::replay_events` associativity.
//!
//! `replay_events` is intended to fold a sequence of `Event`s into a
//! `DustLocalState`. Streaming consumers (live indexers / per-block
//! materializers) call it repeatedly on smaller chunks; batch consumers
//! call it once over the whole event vector. These two call patterns
//! currently produce *different* `DustLocalState` outputs for the same
//! secret key + event sequence, because the `DustInitialUtxo` branch
//! that collapses non-owner leaves accumulates `gen_collapses: Vec<u64>`
//! but defers applying them until after the *entire* event iter has
//! been consumed, so that intervening `DustGenerationDtimeUpdate` events
//! can still call `update_from_evidence` on uncollapsed leaves.
//!
//! Per-event callers collapse eagerly at the end of each call; the next
//! `DustGenerationDtimeUpdate` then re-fills collapsed leaves via
//! `update_from_evidence`, producing a larger state than the batch call
//! that deferred the collapse past the dtime update.
//!
//! Impact: streaming indexers cannot produce the same byte-serialized
//! state as a batch re-play from genesis even on identical inputs.
//!
//! This test exercises the associativity property
//!
//!     state.replay_events(sk, head ++ tail)
//!   ==
//!     state.replay_events(sk, head).replay_events(sk, tail)
//!
//! and currently fails.

use base_crypto::time::Timestamp;
use midnight_ledger::dust::{
    DustLocalState, DustPublicKey, DustSecretKey, INITIAL_DUST_PARAMETERS, InitialNonce,
};
use midnight_ledger::events::{Event, EventDetails};
use midnight_ledger::structure::{
    CNightGeneratesDustActionType, CNightGeneratesDustEvent, INITIAL_PARAMETERS, LedgerState,
    SystemTransaction,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serialize::tagged_serialize;
use sha2::{Digest, Sha256};
use storage::db::InMemoryDB;

fn hash(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

/// Build a minimal event stream containing a non-owner `DustInitialUtxo`
/// followed by a later `DustGenerationDtimeUpdate` referencing the same
/// generation index. Any split point between the two triggers the bug.
fn emit_events() -> Vec<Event<InMemoryDB>> {
    let mut rng = StdRng::seed_from_u64(0x42);
    let mut ledger: LedgerState<InMemoryDB> = LedgerState::new("local-test");

    // Owner of the night generation (not the viewer).
    let owner_sk = DustSecretKey::derive_secret_key(&rng.r#gen::<[u8; 32]>());
    let owner_pk = DustPublicKey::from(owner_sk.clone());
    let nonce = InitialNonce(rng.r#gen());

    let t0 = Timestamp::from_secs(1_000);

    // 1) Create — emits `DustInitialUtxo { owner: owner_pk, .. }`.
    let create = SystemTransaction::CNightGeneratesDustUpdate {
        events: vec![CNightGeneratesDustEvent {
            action: CNightGeneratesDustActionType::Create,
            nonce,
            owner: owner_pk,
            time: t0,
            value: 10_000_000,
        }],
    };
    let (next, ev_create) = ledger
        .apply_system_tx(&create, t0)
        .expect("apply create");
    ledger = next;

    // 2) Advance block time past cap.
    let t1 = t0 + INITIAL_DUST_PARAMETERS.time_to_cap();

    // 3) Destroy — emits `DustGenerationDtimeUpdate` for gen idx 0.
    let destroy = SystemTransaction::CNightGeneratesDustUpdate {
        events: vec![CNightGeneratesDustEvent {
            action: CNightGeneratesDustActionType::Destroy,
            nonce,
            owner: owner_pk,
            time: t1,
            value: 10_000_000,
        }],
    };
    let (_, ev_destroy) = ledger
        .apply_system_tx(&destroy, t1)
        .expect("apply destroy");

    let mut all: Vec<Event<InMemoryDB>> = Vec::new();
    all.extend(ev_create);
    all.extend(ev_destroy);
    all
}

#[test]
fn replay_events_is_associative() {
    let events = emit_events();

    // Sanity: the stream must contain both variants we care about.
    let diu_pos = events
        .iter()
        .position(|e| matches!(&e.content, EventDetails::DustInitialUtxo { .. }))
        .expect("test fixture must contain a DustInitialUtxo");
    let dtime_pos = events
        .iter()
        .position(|e| matches!(&e.content, EventDetails::DustGenerationDtimeUpdate { .. }))
        .expect("test fixture must contain a DustGenerationDtimeUpdate");
    assert!(
        diu_pos < dtime_pos,
        "fixture ordering: DIU must precede dtime update; got diu={diu_pos} dtime={dtime_pos}"
    );

    // Viewer owns nothing in this stream, so every DIU is a non-owner DIU
    // for the viewer — the exact path that accumulates gen_collapses.
    let mut rng = StdRng::seed_from_u64(0x1234);
    let viewer_sk = DustSecretKey::derive_secret_key(&rng.r#gen::<[u8; 32]>());

    let state0 = DustLocalState::<InMemoryDB>::new(INITIAL_PARAMETERS.dust);

    // Batch: one call over the whole iter.
    let batch = state0
        .replay_events(&viewer_sk, events.iter())
        .expect("batch replay must succeed");

    // Split between the DIU and the dtime update.
    let (head, tail) = events.split_at(dtime_pos);
    let split = state0
        .replay_events(&viewer_sk, head.iter())
        .expect("head replay must succeed")
        .replay_events(&viewer_sk, tail.iter())
        .expect("tail replay must succeed");

    let mut batch_bytes = Vec::new();
    tagged_serialize(&batch, &mut batch_bytes).expect("serialize batch");
    let mut split_bytes = Vec::new();
    tagged_serialize(&split, &mut split_bytes).expect("serialize split");

    eprintln!(
        "batch: {:>6} B  sha256={}",
        batch_bytes.len(),
        hash(&batch_bytes)
    );
    eprintln!(
        "split: {:>6} B  sha256={}",
        split_bytes.len(),
        hash(&split_bytes)
    );

    assert_eq!(
        batch_bytes,
        split_bytes,
        "replay_events is not associative — splitting the event stream \
         between a non-owner DustInitialUtxo and its later \
         DustGenerationDtimeUpdate produces a different DustLocalState \
         than a single batch call. batch={} B, split={} B.",
        batch_bytes.len(),
        split_bytes.len(),
    );
}
