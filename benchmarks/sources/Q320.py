# Q320  TTOpt: A Maximum Volume Quantized Tensor Train-based Optimization and its Application to Reinforcement Learning

table(8, "Table 3", [
    {"format":"N = 3","benchmark":"Swimmer-v3","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 3","benchmark":"Swimmer-v3","metric":"Standard deviation of final cumulative reward"},
    {"format":"N = 3","benchmark":"LunarLanderContinuous-v2","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 3","benchmark":"LunarLanderContinuous-v2","metric":"Standard deviation of final cumulative reward"},
    {"format":"N = 3","benchmark":"InvertedPendulum-v2","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 3","benchmark":"InvertedPendulum-v2","metric":"Standard deviation of final cumulative reward"},
    {"format":"N = 3","benchmark":"HalfCheetah-v3","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 3","benchmark":"HalfCheetah-v3","metric":"Standard deviation of final cumulative reward"},
    {"format":"N = 2^8","benchmark":"Swimmer-v3","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 2^8","benchmark":"Swimmer-v3","metric":"Standard deviation of final cumulative reward"},
    {"format":"N = 2^8","benchmark":"LunarLanderContinuous-v2","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 2^8","benchmark":"LunarLanderContinuous-v2","metric":"Standard deviation of final cumulative reward"},
    {"format":"N = 2^8","benchmark":"InvertedPendulum-v2","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 2^8","benchmark":"InvertedPendulum-v2","metric":"Standard deviation of final cumulative reward"},
    {"format":"N = 2^8","benchmark":"HalfCheetah-v3","metric":"Mean final cumulative reward","direction":"higher"},
    {"format":"N = 2^8","benchmark":"HalfCheetah-v3","metric":"Standard deviation of final cumulative reward"},
], [
    ({"method":"TTOPT"}, "357.50 6.59 290.29 24.40 1000.00 0.00 4211.02 211.94 311.82 29.61 286.87 21.65 1000.00 0.00 2935.90 544.11"),
    ({"method":"GA"}, "349.91 10.04 283.05 16.28 893.00 283.10 2495.37 185.11 359.79 4.21 213.75 99.67 222.86 342.79 3085.80 842.76"),
    ({"method":"CMAES"}, "342.31 36.07 214.55 93.79 721.00 335.37 2549.83 501.08 340.54 78.90 221.95 133.80 621.00 472.81 2879.46 929.55"),
    ({"method":"OPENES"}, "318.39 44.61 114.97 113.48 651.86 436.37 2423.16 602.43 109.39 40.11 73.08 163.33 224.71 217.51 1691.22 976.96"),
],
    model="Policy network with three hidden layers",
    protocol="10 random seeds",
    notes="Section 3.2 identifies the finer weight grid as N = 256. Mean and standard deviation are separate cells.")

coverage("Table 3 records the discrete-policy results in all four environments. The synthetic function optimization experiments in Tables 1 and 2 and training curves are excluded.")
