# Rotations and equivalent maps

For column inputs, `x′=Rx` requires `W′=WR⁻¹`. Orthogonality makes the inverse a transpose. The pair can preserve the dense product while changing which coordinates share a quantizer. Nonlinearities and position-dependent maps limit where the pair can move.

**First check.** Test with rounding disabled and a nonsymmetric orthogonal R. A shared post-RoPE rotation preserves dot products. Moving it before RoPE requires compatibility with relative position rotations. Test distinct positions, since equal positions hide the error.

**In the code.** In [QuIP](../implementations/traces/QuIP.md) check that the reported loss uses the same basis for the residual and the second moment. For [FlatQuant](../implementations/traces/FlatQuant.md), verify matched query and key transformations on dense logits before testing any rounding.

## Evidence

- [QuIP, Alg. 1, lines 4–5](https://arxiv.org/abs/2307.13304v2) — After diagonal rescaling, QuIP rotates W to UWVᵀ and the corresponding input metric H to VHVᵀ.
- [QuaRot, Stages 1a–1b, PDF pp. 4–5](https://arxiv.org/abs/2404.00456v2) — QuaRot folds normalization gains into adjacent weights and inserts a Hadamard transform before the FFN down projection with compensation in that projection.
- [QuaRot, Eqs. 13–14](https://arxiv.org/abs/2404.00456v2) — QuaRot applies the same per-head Hadamard transform to queries and keys after position encoding, preserving their dot products.
- [SpinQuant, §3.2, Eqs. 2–4](https://arxiv.org/abs/2405.16406v4) — SpinQuant uses Cayley SGD to optimize orthogonal rotations against calibration task loss with pretrained weights fixed and quantization in the forward pass.
- [SliceGPT, PDF p. 3 footnote 2, Eq. 2 and Theorem 1, Eqs. 3–7](https://arxiv.org/abs/2401.15024v2) — With gain-free RMSNorm, SliceGPT preserves the transformer function under a shared orthogonal change of residual basis applied consistently to embeddings, block inputs and outputs, output biases and the head.

[Implementation](../details/rotations.md) · [Numerical test](../checks/rotations.py) · [More papers](../papers/rotations.md)

Related · [diagonal scaling and clipping](activations.md)
