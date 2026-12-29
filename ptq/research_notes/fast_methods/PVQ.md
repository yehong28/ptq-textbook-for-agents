# PVQ · v2

[arXiv:2410.16926 v2](https://arxiv.org/html/2410.16926v2) · HTML §3.3 and Table 3

**Mechanism.** After rotation, the method budgets bits for vector direction and amplitude separately. Activation coding can be changed independently of weight coding.

**Reported result.** At 4.125 bits each for weights and activations, group 128, holding PVQ weights fixed and changing activation RTN to PVQ lowers Llama-3-8B test perplexity from 7.16 to 6.89. Mixtral-8x7B moves from 4.40 to 4.57.

**Test to run.** Repeat at equal measured storage and time the activation path. The two architectures already give opposite directions for this specific switch.

**Unchecked.** Kernel performance, full task protocol and independent execution.
