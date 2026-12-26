# Dandelion: a faster radiotherapy dose calculation

<p style="font-style: italic; font-size: 17px; text-align: center;">A small attempt to bring a touch of <span style="color:#c0392b">c</span><span style="color:#b9550a">o</span><span style="color:#94700a">l</span><span style="color:#2e7d52">o</span><span style="color:#0066cc">u</span><span style="color:#7a4fc0">r</span> to the lives of those whose worlds have turned <span style="color:#000000">g</span><span style="color:#3d3d3d">r</span><span style="color:#6b6b6b">e</span><span style="color:#949494">y</span>.</p>

## The problem

Before a patient gets radiotherapy, software must plan the treatment. It decides how strong each small part of each beam should be. The goal is to give enough dose to the tumour, and as little as possible to the healthy tissue around it.

There is no direct way to find the best plan. The software tries one, calculates the dose in the body, improves the plan, and calculates again. This can happen many times, so a faster dose calculation helps the whole process.

The calculation itself looks simple:

```
dose = A * x
```

Here `x` says how strong each part of the beams is. `A` is a large matrix. Each row is one small point in the body, and each column is one small part of a beam. Most points get dose from only a few beam parts, or from none, so most of the matrix is zero. This is called a sparse matrix-vector product.

I started from a paper by [Liu et al.](https://arxiv.org/abs/2103.09683) from 2021. They wrote a GPU kernel for exactly this product. It stores the matrix values in 16 bits to save memory, and does the arithmetic in 64 bits to stay accurate. It also gives the same bits on every run, which matters for medical software. I did not find public code, so I wrote my own version from the paper.

This post is about how I made that kernel faster. I call the result Dandelion.

I used two GPUs that are relatively affordable and easy to access: the NVIDIA L4 and T4. The matrices come from real patient cases in the public [CORT dataset](https://doi.org/10.1186/2047-217X-3-37): one prostate case and one liver case. The liver matrix has 104 million nonzero values.

## The obvious idea

A sparse product reads a lot of data and does little arithmetic with it. So the usual rule is: the kernel waits for memory. To make it faster, read less data.

There was an easy way to do that. For each nonzero value, the kernel reads two things: the value (2 bytes) and its column number (4 bytes). But these matrices have fewer than 4,000 columns. A column number fits in 2 bytes.

So 6 bytes become 4. If the kernel really waits for memory, it should run almost 1.5 times faster.

It did not:

| | L4 prostate | L4 liver | T4 prostate | T4 liver |
| --- | --- | --- | --- | --- |
| Speedup with small column numbers | 1.17x | 1.16x | 1.03x | 1.03x |

On the T4, I removed about a third of the data and gained almost nothing.

## The clue

I measured how fast each GPU can read its memory, and compared the kernel with that limit:

| Share of read bandwidth used | L4 prostate | L4 liver | T4 prostate | T4 liver |
| --- | --- | --- | --- | --- |
| Original kernel | 62% | 56% | 33% | 31% |
| With small column numbers | 50% | 45% | 23% | 22% |

A kernel that waits for memory uses almost all of the bandwidth, because it takes data as fast as the memory can deliver it. My kernel did not do that. On the T4, it used only about a third.

After the change, the share went down even more. The kernel had less data to read, but it did not run much faster, so the memory simply had less to do. This told me that the memory was not the main problem. Something else was holding the kernel back.

## The test

My next suspect was the arithmetic. The L4 and T4 are not built for 64-bit math: the L4 runs it 64 times slower than 32-bit math, and the T4 32 times slower. Normally this does not matter for a sparse product, because there is so little arithmetic. But maybe here it did.

I tested it directly. More than 80% of the rows in these matrices contain only zeros, so I first left those rows out. Then I changed only the arithmetic, from 64-bit to 32-bit. The matrix data stayed exactly the same.

It ran 1.4x to 1.5x faster on the L4, and 1.8x to 1.9x faster on the T4.

So the kernel was not only waiting for memory. It was also waiting for the few 64-bit units on the chip.

The easy fix would be to stay with 32-bit arithmetic. But the largest error in any dose value then grows from about 5e-15 to about 2e-7, and I wanted to keep the accuracy of the original. So the question became: can I keep the 64-bit results, but do less 64-bit work?

## Where the 64-bit work hides

The biggest surprise was *where* this work comes from.

A GPU runs threads in groups of 32. The original kernel gives a whole group to every row. Each thread multiplies some of the values and keeps its own partial sum. At the end, the 32 partial sums must become one number, and that takes 5 more rounds of 64-bit additions.

For a long row, 5 extra rounds are nothing. But these rows are short. In the liver matrix, a typical row has 36 values. With 32 threads, that is 2 rounds of real work, and then 5 rounds just to combine the result.

So I gave short rows fewer threads. With 8 threads, the same row needs 5 rounds of real work and 3 rounds to combine. And now one group of 32 threads can work on four rows at the same time.

FIGURE_ROUNDS

For four typical rows, 28 rounds become 8. To make this possible, I sort the rows by length once, before the first calculation. Then rows with the same number of threads sit next to each other.

There was a second hidden cost. Every matrix value is stored in 16 bits and must become a 64-bit number before it is used. The normal conversion seems to use the same busy 64-bit units. But for normal numbers, this conversion is only moving bits to new places and correcting the exponent. Integer instructions can do that, and the GPU has plenty of units for them. I checked it for every normal 16-bit value, and the result is always exact.

FIGURE_STEPS

## Was it really the 64-bit work?

Fewer threads per row could also help for another reason, so I wanted a control. I made the same change in the 32-bit version of the kernel, where the arithmetic is cheap. If the gain comes from saving 64-bit work, it should mostly disappear there.

| Gain from fewer threads | L4 prostate | L4 liver | T4 prostate | T4 liver |
| --- | --- | --- | --- | --- |
| With 64-bit arithmetic | 1.27x | 1.26x | 1.37x | 1.35x |
| With 32-bit arithmetic | 1.00x | 1.04x | 1.17x | 1.20x |

On the L4 it almost disappears. On the T4 about half of it stays. So the explanation is mostly right, but not complete: on the T4, using threads better also helps for other reasons.

One caution about the L4: there, the 32-bit version already used about 85% of the read bandwidth, so it had little room to improve. That makes the T4 the cleaner test.

## The first idea, again

Now back to the small column numbers, the idea that disappointed me at the start. In the new kernel, I switched them off and on again.

FIGURE_INDEX

The same change that gave 17% on the L4 now gives 43%. The new kernel uses about 84% of the L4's read bandwidth, so now it really is waiting for memory, and reading less data finally pays.

The idea was never bad. It was only too early. It could not help much while another limit was in the way.

On the T4 the gain also grew, but less. The new kernel uses only about half of the T4's bandwidth, and the 32-bit version is still faster there. So on the T4, some of the 64-bit limit is still present.

## The result

Here is Dandelion against three others: my version of the Liu kernel, and two algorithms from cuSPARSE, NVIDIA's own library. ALG2 is repeatable, like Dandelion. ALG1 was not repeatable on these matrices.

| | Dandelion | vs Liu | vs ALG2 | vs ALG1 |
| --- | --- | --- | --- | --- |
| L4, prostate | 0.917 ms | 2.03x | 1.91x | 1.87x |
| L4, liver | 1.978 ms | 2.30x | 2.04x | 2.02x |
| T4, prostate | 1.386 ms | 2.37x | 2.27x | 2.01x |
| T4, liver | 3.293 ms | 2.35x | 2.23x | 1.97x |

I left out the rows with only zeros for cuSPARSE too, because it runs faster that way. Each time is the median of 1000 runs. The T4 times are less stable: the median is 11% to 14% above the fastest run, against less than 1% on the L4.

## What I would not claim

- **This is not clinical software.** It is a study of performance, and it must not be used to plan treatments.
- **Two patient cases are not many.** The prostate case uses 20 of its 180 beams.
- **Sorting the rows costs time.** On the L4 it takes 0.5 to 1.0 seconds per matrix, and pays off after about 500 calculations against ALG2.
- **It is only half of the work.** Treatment planning usually also needs the product with the transposed matrix, which I did not build.
- **The parts are mostly known.** Small indices, sorted rows and integer conversion have been used in other codes. As far as I know, the new part is showing that 64-bit arithmetic limits this dose kernel on real patient matrices, and combining these ideas to reduce that limit.

## The takeaway

"Sparse kernels wait for memory" is a good rule, and I believed it here too. But it is a rule about the kernel *and* the GPU. On a GPU with few 64-bit units, a small amount of 64-bit arithmetic can be enough to break it.

Two habits helped me. The first is to check how much bandwidth the kernel really uses. If it reads less data and does not get much faster, memory was not the main limit. The second is to change one thing at a time. Changing only the arithmetic showed the problem in one test.

And do not throw away an idea because it failed once. Test it again after you remove the next limit.

The code, the tests and all results are on [GitHub](https://github.com/midiareshadi/dandelion). One command downloads the data and repeats every measurement.
