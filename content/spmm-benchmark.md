# Dense matmul beats sparse formats at LLM attention sparsity

<div class="finding-box">
<p><strong>Revised November 2026.</strong> I re-examined the benchmark methodology
and re-ran every measurement on both platforms. The vendor baseline now excludes
format conversion, and a dense <code>torch.matmul</code> control has been added.
Both changes materially affect the results reported here. The earlier figures
remain in the repository history.</p>
</div>

Attention score matrices in large language models are mostly zeros. After
softmax, only a small fraction of token pairs carry real attention weight. This
is the heavy-hitter pattern described by
<a href="https://arxiv.org/abs/2306.14048" target="_blank">H2O</a>,
<a href="https://arxiv.org/abs/2404.14469" target="_blank">SnapKV</a> and
<a href="https://arxiv.org/abs/2309.17453" target="_blank">StreamingLLM</a>.

The obvious move is to stop multiplying the zeros. This post measures whether
that pays.

The short answer is no. At every sparsity level I tested, up to 99%, an ordinary
dense matrix multiply is faster than every sparse approach, including my own
Triton kernels.

## What I measured

The operation is SpMSpM (sparse times sparse matrix multiplication). I compared
six paths.

Three are Triton kernels I wrote: inner-product, outer-product, and Gustavson's
algorithm. These are the three dataflows analysed for hardware accelerators by
<a href="https://people.csail.mit.edu/sanchez/papers/2021.gamma.asplos.pdf" target="_blank">Zhang et al.</a>;
this is their comparison moved onto a graphics processing unit.

Two are the vendor sparse library — cuSPARSE on NVIDIA, rocSPARSE on AMD —
measured two different ways, explained below.

One is `torch.matmul`, the dense control.

| Path | What it does |
| --- | --- |
| `vendor_prepared` | the sparse library call alone, inputs already in CSR |
| `vendor_full` | convert inputs to CSR, multiply, convert result back to dense |
| `dense_matmul` | `torch.matmul`, no sparsity exploited |
| `outer_product` | C += Σ A[:,k] × B[k,:], dense tiling with `tl.dot` |
| `inner_product` | C[i,j] = dot(A[i,:], B[:,j]), A in CSR |
| `gustavson` | C[i,:] += A[i,k] × B[k,:], A in CSR |

Six attention shapes from LLaMA 1-7B — Q×K<sup>T</sup> and scores×V at
sequence lengths 512, 1024 and 2048. Sparsity is top-k per row at 70%, 90%,
95%, 98% and 99%.

### Hardware

| Hardware | Architecture | Memory | Peak bandwidth |
| --- | --- | --- | --- |
| NVIDIA T4 | Turing, Tensor Cores | 16GB GDDR6 | 300 GB/s |
| AMD MI300X | CDNA3, Matrix Cores | 192GB HBM3 | 5,300 GB/s |

Software differs between the two, which is worth noting when comparing across
them: T4 ran torch 2.14.1 with triton 3.8.0 on CUDA 13.0, MI300X ran torch
2.11.0 with triton 3.6.0 on ROCm 7.2.

### Timing

Timing uses CUDA events rather than `time.perf_counter()`. Each point is
measured five times at fifty iterations, and I record the median along with the
spread between the fastest and slowest run. Colab T4 instances are shared and
they throttle, so a single measurement is not trustworthy on that platform.

## Two baselines for the vendor, not one

A sparse library needs its inputs in a sparse format. The usual one is CSR
(Compressed Sparse Row). Getting there from a dense tensor costs something, and
so does converting the result back.

Whether those costs belong in the measurement depends on the question. If you
are asking "should I convert my dense data to sparse for this one operation",
they do. If you are asking "how fast is this library", they do not, because a
real pipeline keeps its data in sparse form and pays the conversion once or
never.

The second question is the one this benchmark is asking, so `vendor_prepared`
is the baseline used throughout. But the gap between the two is large enough to
be worth showing.

FIGURE_VENDOR_DECOMPOSITION

The two platforms spend their time in different places. On T4, the cuSPARSE call
itself is 86% of the total — the library is genuinely the bottleneck. On
MI300X, rocSPARSE is fast, and 73% of the time goes to converting the sparse
result back to dense.

This has a consequence worth stating directly. Measured fairly, rocSPARSE is
faster than cuSPARSE at every shape and sparsity level tested, but by a margin
that varies widely: a median of 1.8x, rising to 26x at the largest shape and
70% sparsity, where `vendor_prepared` is 1,338 microseconds on MI300X against
34,918 on T4.

## Result: dense wins everywhere

FIGURE_FAIR_LATENCY

Sixty measured points — six shapes, five sparsity levels, two platforms.
`torch.matmul` is the fastest path in all sixty.

FIGURE_DENSE_VS_OUTER

The margin over my best Triton kernel runs from 1.3x to 3.7x.

The reason is structural, and it is the thing I would most want a reader to take
from this post. My outer-product kernel does not test for zeros. It walks every
tile of the k dimension and calls `tl.dot()` on all of them, multiplying the
zeros along with everything else. It performs the full dense computation.

That makes it a dense kernel competing against cuBLAS and rocBLAS, not a sparse
kernel competing against cuSPARSE. Written that way, the result is the expected
one: a hand-written Triton kernel does not beat fifteen years of vendor tuning
on the same instruction.

The sparse paths that do skip zeros — inner-product and Gustavson — lose for a
different reason. They gather rows of B indexed by the sparse column indices of
A. Those gathers are irregular, they do not coalesce, and they cannot feed the
tensor cores efficiently. The arithmetic saved does not cover the memory cost.

## Result: the advantage shrinks as sparsity rises

| Sparsity | Mean outer-product speedup over `vendor_prepared`, T4 | MI300X |
| --- | --- | --- |
| 70% | 41.8x | 21.3x |
| 90% | 9.6x | 13.8x |
| 95% | 5.5x | 11.9x |
| 98% | 4.5x | 10.8x |
| 99% | 4.3x | 7.8x |

The mechanism is simple. As sparsity rises, the vendor library has fewer
non-zeros to process and gets faster. The outer-product kernel does the full
dense computation regardless, so its time barely moves. The gap closes from one
end only.

This also means the crossover — the sparsity at which skipping zeros starts to
pay — is not in this range. At 99% sparsity, with one non-zero value in a
hundred, dense still wins on both platforms. Wherever the crossover is, it is
past the point where attention sparsity lives.

## Among the sparse approaches, outer-product still wins

Setting the dense control aside and comparing only the sparse paths, the ranking
from the original analysis holds.

Outer-product beats `vendor_prepared` in 30 of 30 points on both platforms.
Inner-product and Gustavson beat it in 21 and 23 of 30 on T4, and 30 and 28 of
30 on MI300X.

So the dataflow comparison is intact: for this access pattern, an outer-product
formulation maps onto a graphics processing unit better than a gather-based one.
The GAMMA paper found Gustavson ahead of inner-product on tensor accelerators;
on a graphics processing unit the two are within a few percent of each other,
and outer-product is ahead of both.

That is a real finding about dataflow. It is not a finding about how to compute
sparse attention quickly, because the thing that computes it quickly is
`torch.matmul`.

## Limitations

**The shapes are too small to saturate MI300X.** `dense_matmul` takes 15 to 17
microseconds on every shape I tested, from 512x128x512 up to 2048x2048x128. That
is a sixteenfold range in arithmetic at roughly constant time, which means
kernel launch latency dominates, not compute. The dense-wins result holds for
shapes of this size — which is the regime attention actually runs in — but I
cannot extend it to larger matrices from this data.

**The Triton kernels are not tuned.** Block sizes are hardcoded at
`BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32` with no autotuning and no per-platform
adjustment. An untuned kernel losing to cuBLAS is a weaker result than a tuned
one losing. The gap would narrow with tuning. Whether it would close is an open
question, and the fact that the same block sizes were used on both Turing and
CDNA3 makes it more open still.

**No bandwidth analysis.** An earlier version of this post reported achieved
memory bandwidth per algorithm. Those figures were derived from timings that
included format conversion, so they are not recoverable from the corrected data
and are withdrawn rather than updated. Redoing them properly needs another run.

**Top-k row sparsity is one pattern.** Real attention sparsity has structure —
sinks, locality, head-dependent behaviour — that a uniform top-k mask does not
reproduce. A format that exploits that structure might do better than the
general-purpose CSR path measured here.

## What I take from this

The data is sparse, but not sparse enough, and not arranged in a way these
formats exploit. Within that range, the arithmetic saved by skipping zeros does
not cover what it costs to find them.

The broader point is about method rather than kernels. A benchmark that compares
several variants of one approach against each other will always produce a
ranking, and the winner will always look good. It tells you nothing about
whether the approach was worth taking. That requires a control from outside the
family being tested, and in this case the control was four lines of code and it
changed the answer.

## Code

All kernels, the benchmark, and the raw results:
<a href="https://github.com/midiareshadi/dataflow-bench" target="_blank">github.com/midiareshadi/dataflow-bench</a>

```
git clone https://github.com/midiareshadi/dataflow-bench.git
cd dataflow-bench
pip install torch triton pandas numpy matplotlib

python3 sparse/benchmark_fair.py

# results as published:
#   sparse/results/fair_results_t4.csv
#   sparse/results/fair_results_mi300x.csv
```

## References

- Gamma: Leveraging Gustavson's Algorithm to Accelerate Sparse Matrix Multiplication:
  <a href="https://people.csail.mit.edu/sanchez/papers/2021.gamma.asplos.pdf" target="_blank">Zhang et al., ASPLOS 2021</a>
- H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models:
  <a href="https://arxiv.org/abs/2306.14048" target="_blank">Zhang et al., 2023</a>
- SnapKV: LLM Knows What You are Looking for Before Generation:
  <a href="https://arxiv.org/abs/2404.14469" target="_blank">Li et al., 2024</a>
- StreamingLLM — Efficient streaming with attention sinks:
  <a href="https://arxiv.org/abs/2309.17453" target="_blank">Xiao et al., 2023</a>
- Triton:
  <a href="https://github.com/openai/triton" target="_blank">github.com/openai/triton</a>
