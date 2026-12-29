## Can fewer rejected refits give a worse result?

Can a table refit fail even when all indices stay fixed? The [feedback pilot](../lab/representation_pilot.py) reuses 4,096 synthetic Gaussian rows of length 16 from eight seeds at each input correlation $H_{ij}=\rho^{|i-j|}$.

Encode each row with two values $\pm s$. Carry $\rho$ times the preceding rounding residual into each lookup. Initialize $s$ from absolute weights, weighting all but the last by $1-\rho^2$ and the last by one. **Saved** refits that mean on the actual lookup inputs. **Fixed** minimizes $EHE^\top$ for the original signs. Replay each proposal once, retaining the lower loss per row. Gain measures the reduction in total loss.

| Correlation | Fit | Worse on replay | Worse with unchanged signs | Gain |
| ---: | --- | ---: | ---: | ---: |
| 0.5 | Saved | 1,645 | 1,343 | 3.19% |
| 0.5 | Fixed | 208 | 0 | 3.69% |
| 0.9 | Saved | 1,816 | 758 | 20.38% |
| 0.9 | Fixed | 364 | 0 | 18.34% |

At zero correlation neither method changed the result. At 0.9, Saved lost more trials but won on total loss in every seed. Changed signs contributed 18.75 percentage points of its gain. Restricting the search to stable assignments could discard most of that opportunity.

This tests one-bit feedback under a specified covariance. In a model run, separate gain by assignment changes. Acceptance alone favors the wrong proposal here.
