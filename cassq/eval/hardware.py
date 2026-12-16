"""Analytic memory accounting (no kernel timing: no low-bit scan kernel exists
in this project; see DECISION_LOG D4).

Bytes per sequence and layer for Mamba2 state-related buffers:
  * persistent SSM state: H*P*N values
  * chunk-state workspace of the chunked prefill: n_chunks*H*P*N values
  * exact replay (vLLM RFC 55524): fp32 boundary state + raw inputs of the
    partial chunk: (chunk-1)*(H*P + 2*G*N + H) values of the scan inputs
    (x, B, C, dt) in their storage dtype, plus the fp32 state.
"""


def bytes_state(H, P, N, bits):
    return H * P * N * bits / 8


def bytes_chunk_workspace(H, P, N, n_chunks, bits, scale_bits=32, group=None):
    group = group or N
    vals = n_chunks * H * P * N
    return vals * bits / 8 + (vals / group) * scale_bits / 8


def bytes_exact_replay(H, P, N, G, chunk, input_bits=16):
    return H * P * N * 4 + (chunk - 1) * (H * P + 2 * G * N + H) * input_bits / 8
