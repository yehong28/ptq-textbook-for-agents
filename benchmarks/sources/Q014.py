# Quantized Decentralized Stochastic Learning over Directed Graphs
table(8,"Section 6, Figure 4 discussion",[dict(model="Neural network with 10 sigmoid hidden units")],[
    (dict(method="Algorithm 2, 8-bit communication"),"5"),
],benchmark="MNIST",metric="Reduction in communicated bits vs exact push-sum",unit="×",direction="higher",
   protocol="G1 with 10 nodes, 1000 samples per node, mini-batch size 10")
coverage("Explicit reduction reported for the MNIST training experiment in Section 6. No main-body benchmark tables. Omits gossip and convex optimization examples and curve readings.")
