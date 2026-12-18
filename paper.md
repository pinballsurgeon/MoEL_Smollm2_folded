# Allocating low rank attention projections at fixed storage

## Abstract

We replace attention output matrices in SmolLM2-135M with learned pairs of rectangular factors. At a fixed saving of 2,543,616 BF16 bytes, twelve rank-196 substitutions yield lower teacher KL and next-token loss than eight rank-150 substitutions on nine document prefixes. Shifting the layer interval changes the balance between teacher fidelity and label loss.

## Method

For a projection of width 576, the replacement is y = U(Vx), where U has shape 576 × r and V has shape r × 576. Its BF16 numeric payload is 2 × 2 × 576 × r bytes. The common reference slice covers layers 10–21. The eight-substitution arm retains four dense matrices. Both arms retain 5,419,008 numeric bytes across the slice.

Initialize factors by activation-weighted SVD on 24 windows of 64 tokens. Optimize the factors with AdamW and a mixture of 95% bucketed teacher KL and 5% label loss. Screen rates of 0.00003 and 0.0001 for 20 updates each. Minimize validation teacher KL among checkpoints with mean validation NLL at or below their own initialization. The eight- and twelve-layer arms select steps 20 and 5 at the lower rate.

## Results

| Allocation | Teacher KL | Mean NLL delta | Worst document delta | Top token agreement |
| --- | ---: | ---: | ---: | ---: |
| Eight, layers 10–17 | 0.03084 | +0.02190 | +0.04186 | 89.14% |
| Twelve, layers 10–21 | 0.02300 | +0.01855 | +0.03226 | 90.53% |

The panel contains three code, three Markdown, and three JSON prefixes of 224 tokens each. Twelve substitutions give lower KL on each group. Eight give lower mean NLL on JSON. At rank 196, the earlier interval 7–18 gives lowest mean KL, the later interval 16–27 gives lowest mean NLL, and the centered interval 10–21 gives lowest worst-document NLL delta among the three.

## Scope

Fold count and placement change together in the matched-budget comparison. The same panel informed later development. Cache continuation agrees with full-sequence execution within 7.1e-5 maximum absolute logit error on the tested prefix. CPU timing is inconclusive. The patch uses independent factor pairs. Recurrent sharing and routing are open experiments.

## Reproduction and remaining evidence

The release includes a factor manifest and a dense versus folded generation runner. A submission version needs an independent text panel, matched ordinary SVD and activation-weighted SVD controls, document-level uncertainty, free-generation evaluation, related work, and the exact upstream revision.
