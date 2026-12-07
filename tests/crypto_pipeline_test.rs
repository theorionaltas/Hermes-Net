//! End-to-end cryptographic pipeline & adversarial replay/tamper tests for Phase 1.

use std::collections::HashSet;

use bytes::Bytes;
use hermes_net::core::{
    HermesError, PacketHeader, SemanticPacket, SemanticPayload, CURRENT_VERSION, DTYPE_FP32,
    HERMES_MAGIC, PACKET_HEADER_SIZE,
};
use hermes_net::guard::{
    cipher_from_key, make_nonce, GuardError, HandshakeSession, NodeIdentity, ReplayFilter,
    SignedHandshakeMessage, MIN_ENCRYPTED_WIRE_LEN,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn establish_authenticated_session() -> (
    NodeIdentity,
    NodeIdentity,
    [u8; 32],
    [u8; 32],
    [u8; 32],
    [u8; 32],
) {
    let alice_id = NodeIdentity::generate();
    let bob_id = NodeIdentity::generate();

    let alice_hs = HandshakeSession::new();
    let bob_hs = HandshakeSession::new();

    let now = 1_700_000_000_000u64;
    let alice_msg_wire = alice_hs.create_signed_message(&alice_id, now, true).encode();
    let bob_msg_wire = bob_hs.create_signed_message(&bob_id, now, false).encode();

    // Mutual Ed25519 identity authentication before ECDH derivation
    let bob_verified_alice_pub = SignedHandshakeMessage::decode(&alice_msg_wire)
        .expect("decode alice handshake")
        .verify(&alice_id.node_id())
        .expect("verify alice Ed25519 signature");
    let alice_verified_bob_pub = SignedHandshakeMessage::decode(&bob_msg_wire)
        .expect("decode bob handshake")
        .verify(&bob_id.node_id())
        .expect("verify bob Ed25519 signature");

    let (alice_send, alice_recv) = alice_hs.derive_keys(&alice_verified_bob_pub, true);
    let (bob_send, bob_recv) = bob_hs.derive_keys(&bob_verified_alice_pub, false);

    assert_eq!(alice_send, bob_recv);
    assert_eq!(alice_recv, bob_send);

    (alice_id, bob_id, alice_send, alice_recv, bob_send, bob_recv)
}

#[test]
fn full_authenticated_handshake_and_bidirectional_semantic_pipeline() {
    let (alice_id, bob_id, alice_send, alice_recv, bob_send, bob_recv) =
        establish_authenticated_session();

    let alice_tx = cipher_from_key(&alice_send);
    let alice_rx = cipher_from_key(&alice_recv);
    let bob_tx = cipher_from_key(&bob_send);
    let bob_rx = cipher_from_key(&bob_recv);

    let mut bob_replay = ReplayFilter::new(5_000);
    let mut alice_replay = ReplayFilter::new(5_000);
    let now = 1_700_000_000_500u64;

    // 1. Alice -> Bob: 1x128 FP32 LatentTensor
    let tensor_bytes: Vec<u8> = (0..128u32)
        .flat_map(|i| ((i as f32) * 0.25).to_le_bytes())
        .collect();
    let alice_pkt = SemanticPacket {
        header: PacketHeader::new(0, 101, 1, now, alice_id.node_id()),
        payload: SemanticPayload::LatentTensor {
            dims: [1, 128, 1, 1],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(tensor_bytes),
        },
    };

    let wire = alice_pkt.seal_to_wire(&alice_tx).expect("alice seal");
    assert!(wire.len() > MIN_ENCRYPTED_WIRE_LEN);
    // Verify exact Section 3.1 wire offsets
    assert_eq!(u16::from_be_bytes([wire[0], wire[1]]), HERMES_MAGIC);
    assert_eq!(wire[2], CURRENT_VERSION);
    assert_eq!(&wire[24..56], &alice_id.node_id());
    assert_eq!(&wire[56..68], &make_nonce(1));

    let received_by_bob =
        SemanticPacket::open_from_wire(wire, &bob_rx, &mut bob_replay, now).expect("bob open");
    assert_eq!(received_by_bob, alice_pkt);

    // 2. Bob -> Alice: DiscreteTokens
    let bob_pkt = SemanticPacket {
        header: PacketHeader::new(0, 101, 1, now, bob_id.node_id()),
        payload: SemanticPayload::DiscreteTokens(vec![42, 1337, 99999]),
    };
    let wire_reply = bob_pkt.seal_to_wire(&bob_tx).expect("bob seal");
    let received_by_alice =
        SemanticPacket::open_from_wire(wire_reply, &alice_rx, &mut alice_replay, now)
            .expect("alice open");
    assert_eq!(received_by_alice, bob_pkt);
}

#[test]
fn forged_and_tampered_packets_never_poison_replay_window() {
    let (alice_id, _bob_id, alice_send, _alice_recv, _bob_send, bob_recv) =
        establish_authenticated_session();
    let alice_tx = cipher_from_key(&alice_send);
    let bob_rx = cipher_from_key(&bob_recv);
    let mut bob_replay = ReplayFilter::new(5_000);
    let now = 1_700_000_001_000u64;

    // Legitimate packet seq=1
    let valid_pkt = SemanticPacket {
        header: PacketHeader::new(0, 7, 1, now, alice_id.node_id()),
        payload: SemanticPayload::RawBytes(Bytes::from_static(b"hello-world")),
    };
    let valid_wire = valid_pkt.seal_to_wire(&alice_tx).expect("seal");

    // Attacker modifies sequence_id in header to u64::MAX trying to poison Bob's replay window
    let mut spoofed_high_seq = valid_wire.to_vec();
    spoofed_high_seq[8..16].copy_from_slice(&u64::MAX.to_be_bytes());
    spoofed_high_seq[56..68].copy_from_slice(&make_nonce(u64::MAX));
    assert!(SemanticPacket::open_from_wire(
        Bytes::from(spoofed_high_seq),
        &bob_rx,
        &mut bob_replay,
        now
    )
    .is_err());
    // Window must remain unpoisoned at 0
    assert_eq!(bob_replay.last_seq(), 0);

    // Every single byte offset (header, nonce, tag, ciphertext) tampered must be rejected
    for offset in [0usize, 4, 15, 30, 55, 56, 67, 68, 83, 84, valid_wire.len() - 1] {
        let mut mutated = valid_wire.to_vec();
        mutated[offset] ^= 0x80;
        let res =
            SemanticPacket::open_from_wire(Bytes::from(mutated), &bob_rx, &mut bob_replay, now);
        assert!(res.is_err(), "tamper at byte {offset} should fail");
    }

    // Original untampered packet seq=1 must still be accepted cleanly!
    let accepted =
        SemanticPacket::open_from_wire(valid_wire, &bob_rx, &mut bob_replay, now).expect("valid");
    assert_eq!(accepted, valid_pkt);
    assert_eq!(PACKET_HEADER_SIZE, 56);
}

#[test]
fn pipeline_1000_random_reorder_and_replay_stress_test() {
    let (alice_id, _bob_id, alice_send, _alice_recv, _bob_send, bob_recv) =
        establish_authenticated_session();
    let alice_tx = cipher_from_key(&alice_send);
    let bob_rx = cipher_from_key(&bob_recv);
    let mut bob_replay = ReplayFilter::new(10_000);
    let now = 1_700_000_002_000u64;

    // Pre-generate 250 encrypted wire packets (seq 1..=250)
    let packets: Vec<(u64, Bytes)> = (1..=250u64)
        .map(|seq| {
            let pkt = SemanticPacket {
                header: PacketHeader::new(0, 101, seq, now, alice_id.node_id()),
                payload: SemanticPayload::DiscreteTokens(vec![seq as u32]),
            };
            (seq, pkt.seal_to_wire(&alice_tx).expect("seal"))
        })
        .collect();

    let mut rng = StdRng::seed_from_u64(0xCAFE_BABE);
    let mut seen = HashSet::<u64>::new();
    let mut max_seq = 0u64;
    let mut cursor = 0usize;

    // 1,000 adversarial deliveries mixing forward progression, in-window reorder, and replays
    for _ in 0..1_000 {
        let idx = match rng.gen_range(0..4) {
            0 if cursor < packets.len() => {
                let i = cursor;
                cursor = (cursor + rng.gen_range(1..=3)).min(packets.len());
                i
            }
            1 if cursor > 0 => rng.gen_range(cursor.saturating_sub(63)..cursor),
            2 if !seen.is_empty() => {
                let seq = *seen.iter().nth(rng.gen_range(0..seen.len())).unwrap();
                (seq - 1) as usize
            }
            _ => rng.gen_range(0..packets.len()),
        };

        let (seq, ref wire) = packets[idx];
        let expected_ok = if seq > max_seq {
            true
        } else {
            (max_seq - seq) < 64 && !seen.contains(&seq)
        };

        let result = SemanticPacket::open_from_wire(wire.clone(), &bob_rx, &mut bob_replay, now);
        assert_eq!(
            result.is_ok(),
            expected_ok,
            "unexpected result for seq={seq}, max_seq={max_seq}"
        );

        if expected_ok {
            seen.insert(seq);
            if seq > max_seq {
                max_seq = seq;
            }
        } else {
            assert!(matches!(
                result,
                Err(HermesError::Guard(GuardError::ReplayDetected { .. }))
            ));
        }
    }

    assert!(seen.len() > 50);
}

#[test]
fn clock_drift_attack_rejected() {
    let (alice_id, _bob_id, alice_send, _alice_recv, _bob_send, bob_recv) =
        establish_authenticated_session();
    let alice_tx = cipher_from_key(&alice_send);
    let bob_rx = cipher_from_key(&bob_recv);
    let mut bob_replay = ReplayFilter::new(2_000);
    let now = 1_700_000_010_000u64;

    let stale_pkt = SemanticPacket {
        header: PacketHeader::new(0, 1, 1, now - 5_000, alice_id.node_id()),
        payload: SemanticPayload::RawBytes(Bytes::from_static(b"stale")),
    };
    let wire = stale_pkt.seal_to_wire(&alice_tx).expect("seal");
    let err = SemanticPacket::open_from_wire(wire, &bob_rx, &mut bob_replay, now).unwrap_err();
    assert!(matches!(
        err,
        HermesError::Guard(GuardError::TimeDriftExceeded { .. })
    ));
}
