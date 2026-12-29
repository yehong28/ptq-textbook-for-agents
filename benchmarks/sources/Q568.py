# Q568 | LLMs as Noisy Channels: A Shannon Perspective on Model Capacity and Scaling Laws

table(
    7, "Table 4",
    [
        {"model": "Pythia","format": "4 bit"},
        {"model": "Pythia","format": "3 bit"},
        {"model": "Pythia","format": "2 bit"},
        {"model": "Pythia","format": "Avg ± Std (4, 3 and 2 bit)"},
        {"model": "OLMo2","format": "4 bit"},
        {"model": "OLMo2","format": "3 bit"},
        {"model": "OLMo2","format": "2 bit"},
        {"model": "OLMo2","format": "Avg ± Std (4, 3 and 2 bit)"},
    ],
    [
        ({"method": "Shannon Scaling Law"}, "0.9953 0.9917 0.9602 0.9824±0.02 0.9886 0.9888 0.8869 0.9548±0.06"),
        ({"method": "OpenAI Law"}, "0.9893 0.9817 0.7201 0.8970±0.15 0.9766 0.9871 0.6155 0.8597±0.21"),
        ({"method": "Chinchilla Law"}, "0.9770 0.9688 0.7312 0.8923±0.14 0.9732 0.9700 0.6155 0.8529±0.21"),
        ({"method": "QiD Law"}, "0.9932 0.9883 0.9549 0.9788±0.02 0.9790 0.9791 0.8353 0.9311±0.08"),
        ({"method": "Law of Precision"}, "0.9932 0.9883 0.9549 0.9788±0.02 0.9790 0.9791 0.8353 0.9311±0.08"),
        ({"method": "Symmetric Law"}, "0.9833 0.9735 0.9163 0.9577±0.04 0.9789 0.9745 0.8713 0.9416±0.06"),
        ({"method": "Asymmetric Law"}, "0.9953 0.9895 0.9499 0.9782±0.02 0.9850 0.9882 0.8868 0.9533±0.06"),
    ],
    benchmark="wikitext2",
    split="test",
    metric="Scaling law fit R²",
    direction="higher",
    protocol="GPTQ",
    notes="Fit to test losses over a suite of model checkpoints. Law names follow Table 1 and Section 4.3.",
)

coverage("Extracted Table 4 (p. 7). All Table 4 coefficients and averages retain printed precision and standard deviations, including the matching values for the two perturbation-aware laws. Figure 6 gives the underlying loss contours. Other tables, figures and appendix results remain outside this extraction.")
