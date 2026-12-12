# Qwen4-35B-A3B on llama.cpp Metal, Mac Studio M4 Max 36 GB — summary

## Question
Can expert tensors be kept on SSD and streamed on demand, as an alternative to
loading every parameter into memory?

## Answer
No — and it isn't needed. llama.cpp cannot stream experts from disk, but it
*already* streams the one tensor where it pays off: the n-gram / per-layer
embedding (PLE) table, 37% of the model's weights.

## `--lazy-mode` (`-lzm`): what it actually covers
Row-granular on-demand reads from disk, not opportunistic page-cache behaviour.
The loader names its whitelist; on this model it contains exactly one tensor:

    add: tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled

- `-lzm on` adds nothing over the `auto` default here: the only eligible tensor
  is well past the 4 GiB threshold.
- Expert tensors (`blk.N.ffn_{gate,up,down}_exps`, 176 MiB each) are not in the
  whitelist, and being per-layer they sit below the `auto` threshold anyway. No
  flag moves them to SSD.

## Measured buffer split
| buffer | MiB | state |
|---|---|---|
| `MTL0_Mapped` (weights, experts included) | 18,258 + 398 | GPU-resident, not lazy |
| `CPU_Mapped` (PLE) | 10,987 | read from SSD row by row, on demand |
| `CPU_Mapped` (rest) | 333 | resident |

`use shared buffers = true` plus `Mapped` in the buffer names: the Metal buffer
is a mapping of the file, not a copy. Without `--mlock` none of it is wired.

## Real footprint (`footprint -p <pid>`, server up)
    phys_footprint: 1219 MB (peak 1365 MB)
    1091 MB dirty   Untagged        <- KV cache 64K q8_0 + compute buffers
       0 B / 19 GB  mapped file     <- clean, file-backed

19 GB clean corresponds to the Metal buffers alone, not to the ~32 GB of the
whole model: the PLE pages are **not** resident, so lazy read works as
documented. Because every one of those 19 GB is clean and file-backed, macOS can
drop and re-read them from NVMe with no swap writes — de-facto SSD fallback, at
the cost of a re-read, but with no controllable budget. The only lever against
warmup touching everything at startup is `--no-warmup`.

## Why row-level SSD lookup is viable (derived, not measured)
10,986 MiB / 40 layers ≈ 275 MiB per layer. Assuming a 262,144-entry vocabulary,
that is ~1.1 kB per row, consistent with a PLE width of 1024 at Q8_0. One row per
layer per token → **~44 kB in 40 scattered reads**; at 20 t/s, ~800 IOPS and
~0.9 MB/s. Negligible for NVMe, which is why the behaviour is on by default.
The vocabulary assumption still needs confirming against the GGUF kv dump.

## Comparison with Strata
On this particular table Strata does **less**:
- Qwen3.8-Flash-Next: PLE and friends are always RAM-resident (27,788 MiB),
  unaffected by `-ncmoe`.
- Hy4's cold-SSD tier covers **expert bodies** (~105.8 GB), not the engram, which
  is a separate Q8 file (`Hy4-Flash-Engram-Q8.strata`, 67.58 GB).

Whether a Mac Strata engine streams the engram: unknown, not inferable from the
existing notes.

## MTP
Active and, unlike on the Arc box, worthwhile: `target h rows on the device: yes`,
window `n_max=3`. The Arc corollary — speculative decoding is structurally
pointless with hybrid VRAM/RAM experts, because each extra batch position forces
a fresh expert read from DDR4 — does not apply here: all experts are resident in
the Metal buffer, so the three verification positions reuse the same weights.

## Open, unresolved
A system-wide `vm_stat` taken later shows **8.4 GB file-backed against 18.8 GB
anonymous** — the reverse of the per-process measurement, and anonymous pages
cannot be model weights. Either llama-server was not running at that moment, or
something changed. `Swapouts: 59,738,360` and `Decompressions: 708,164,672` are
cumulative since boot (≈980 GB written to swap), so they say pressure has
occurred, not that it occurs now. Pending check: `pgrep -lf llama-server;
uptime; sysctl -n vm.swapusage`.

## Practical conclusion
Nothing to change. The configuration is already optimal on this axis. Room for
longer context or a heavier quant lies in the 1.09 GB of dirty memory — KV cache
and `-ub` — not in the experts.
