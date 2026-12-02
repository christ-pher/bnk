# Cold start: loading a model from disk

How long the server takes from `./run.sh` to its first answer, where the time went, and what changed on the
`cold-start` branch (2026-12-02). **Cold** means the model's files are not in the OS page cache (the first start
after a reboot, or after other files pushed them out); **warm** is a restart soon after the last one.

## What was slow

Three things, all in how the files were read, none in the GPUs:

1. **The PLE table (Flash-Next, 27-51 GiB) was locked page by page.** The shard mappings are `MADV_RANDOM`
   (the table's rows are read at hashed positions while serving, so readahead would only waste I/O). Locking the
   table (`mlock`, so its rows never go back to disk) then faulted it in 4 KiB at a time with no readahead:
   ~85 MB/s, **five minutes** for 27 GiB on a disk that reads 3.3 GB/s.
2. **The experts' copy into RAM read the files through page faults** at ~1.5 GiB/s, and then handed every page
   back to the kernel (`MADV_PAGEOUT`, the fix for DeepSeek's load stall at the container's memory limit,
   2026-10-28), so **every** start, warm or not, read all the experts from disk again: 31-35 s for IQ3_S, 81 s for
   Q8_0, 55-68 s for DeepSeek.
3. **Every other weight upload** (dense weights, the MTP layer, the vision encoder, drafters, the whole of the
   dense and Inkling models) went through the same `MADV_RANDOM` mapping: 4 KiB faults whenever the file was cold.
   DeepSeek's VRAM-only experts (no copy in RAM) too: **~400 s** of a cold DeepSeek start filled its VRAM cache.
4. **The dense engine's uploads were single-threaded memory work** (~0.6 GiB/s): each matrix got a fresh
   zero-filled buffer for its gathered rows and another for its repacked layout, then a pageable copy to the GPU;
   ~23 s a GPU for the 27B, warm or cold, and ~10 s more converting the DFlash2 drafter's BF16 matrices to Q8_0.

## What changed

All in `src/core/gguf_model.cpp` (`prefetch_mapped`, `stream_mapped`) and `src/cpu/expert_pool.cpp`;
`BNK_FAST_READ=0` restores the old reads for comparison.

- **Read ahead, then use the mapping.** Before the PLE lock and before each engine uploads its weights, the byte
  ranges it is about to touch are read into the page cache with 16 MiB reads on 8 threads (~3.2 GiB/s cold,
  memory speed warm). The mapping's faults then hit memory. The mapping stays `MADV_RANDOM` for serving.
- **Experts: read the files, not the mapping.** A cold source is read in 32 MiB pieces and scattered into the
  arena's blobs as it arrives. With RAM to spare for the files beside the arena (more than arena + files + 24 GiB
  available), the reads go through the page cache and stay there, so the next start copies from memory; without
  (Q8_0, DeepSeek) they use `O_DIRECT`, which bypasses the page cache, so there is nothing to hand back and the
  load stall stays fixed. A warm source (≥ 90% cached, e.g. after a prewarm) is copied from the mapping as before.
  `BNK_KEEP_CACHE=0/1` overrides the choice.
- **DeepSeek's VRAM-only experts** are read ahead in bulk, a layer at a time, before the cache uploads them
  (`ExpertCache::fill`).
- **Uploads reuse page-locked scratch** (`LoadScratch`, `src/core/pinned.cpp`): gathered rows and repacked
  matrices go through a few pinned buffers reused from matrix to matrix (no zero-fill, no fresh page faults, DMA-speed
  copies), freed by themselves 3 s after the last use. **Repacking and BF16 -> Q8_0 conversion run on threads**
  (rows are independent; byte for byte the same result). 27B: a GPU's slice 22 s -> 7 s.
- **A timeline in the engine log.** Every line of a start is prefixed with the seconds since the engine started
  (`[  24.2 s] bnk: experts: ...`), and the start ends with `bnk: ready after N s`.

## Measurements

Seconds from the engine's start to ready (`bnk: ready after`), 2 x V100-PCIe, Samsung 970 EVO Plus (3.3 GB/s),
192 GiB container. Cold: the model's files dropped from the page cache first (`posix_fadvise(DONTNEED)`); warm: a
restart right after a start. Old = master (`BNK_FAST_READ=0` measures the same).

| Model | Cold, old | Cold, new | Warm, old | Warm, new |
|---|---|---|---|---|
| Flash-Next IQ3_S (GSQ-RCO) | 449 | **54** | 66.5 | **31** |
| Flash-Next Q8_0 | 609 | **87** | 120 | **73** |
| DeepSeek V4.1 Flash ds-xs | 566 | **79** | 324 | **63** |
| Inkling 2 Mini Q8_K_XL | 292 | **40** | 33 | 33 |
| Qwen3.8-27B Q8_0 | 424 | **32** | 69 | **23** |

Where the time goes now (warm):

- **IQ3_S**: PLE lock 2.7 s, experts 2.1 s (from the page cache: there is room to keep the files), the VRAM cache
  ~4 s a GPU, MTP 3 s, vision 2 s.
- **Q8_0**: experts 36 s (119.5 GiB read directly at 3.3 GiB/s: 120 GiB of arena + 51 GiB of PLE leave no room to
  keep the files cached), PLE 8.5 s.
- **DeepSeek**: experts 31 s (104 GiB, read directly for the same reason), the drafter's dense upload 4 s.

The 27B's cold start is the warm one plus reading its 27 GiB file once (~8 s at 3.3 GiB/s).

**Checked:** every model's answer to the same prompt at temperature 0 is byte-identical to master's (Q8_0 with the
same routing counts restored before each run: the counts are learned while serving and move the VRAM/CPU split of
the experts, which changes the numerics late in a long answer on any build).

**Not built: keeping the experts' RAM copy across restarts.** The arena could live in `/dev/shm` and be mapped
again by the next engine, but this host's shared memory has no huge pages (`shmem_enabled` = never, no hugetlb
reservation), and page-locking 4 KiB pages is slow. Measured on 8 GiB: mapping a kept copy 1.06 s, page-locking it
2.10 s (anonymous huge-page memory: 0.23 s). For Q8_0's 120 GiB that is ~47 s against the 36 s of reading the files,
and the CPU experts would run on 4 KiB pages. It pays only with huge pages for shared memory on the host (e.g.
`shmem_enabled` = advise and `/dev/shm` mounted `huge=advise`, a Proxmox host setting).

Also left: filling the VRAM cache straight from the files when every expert is resident (IQ3_S on two V100s), which
would make the RAM copy unnecessary there.
