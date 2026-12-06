# LUVLi and inter-canthal normalized localization error

Kumar, A., Marks, T. K., Mou, W., Wang, Y., Jones, M., Cherian, A., Koike-Akino, T., Liu, X., & Feng, C. (2020). *LUVLi Face Alignment: Estimating Landmarks’ Location, Uncertainty, and Visibility Likelihood*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 8233–8243. [CVPR DOI](https://doi.org/10.1109/CVPR42600.2020.00826) · [arXiv:2004.02980](https://arxiv.org/abs/2004.02980) · [Local PDF](Kumar_et_al_CVPR2020_LUVLi.pdf)

## Normalized mean error

For an example with $K$ scored landmarks, $\mathrm{NME}(d)=\frac{1}{K}\sum_{k=1}^K\|\hat{\mu}_k-\mu_k^{\mathrm{GT}}\|_2/d$. Multiply by 100 for percentage units and average the per-example values to summarize a cohort. LUVLi uses the distance between the outer canthi of the two eyes for $\mathrm{NME}_{\mathrm{inter\text{-}ocular}}$ and $\sqrt{w_{\mathrm{box}}h_{\mathrm{box}}}$ for its ground-truth face-box variant. [CVPR paper, evaluation metrics](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kumar_LUVLi_Face_Alignment_Estimating_Landmarks_Location_Uncertainty_and_Visibility_Likelihood_CVPR_2020_paper.pdf#page=6)

For a single FFHQ eye crop, the project's primary denominator is the same eye's annotated canthus span $d_{0,2}^{\mathrm{GT}}=\|\mu_0^{\mathrm{GT}}-\mu_2^{\mathrm{GT}}\|_2$. With $K=1$, the per-eye value is $100\|\hat{\mu}_1-\mu_1^{\mathrm{GT}}\|_2/d_{0,2}^{\mathrm{GT}}$, in percent of the inter-canthal span. Numerator and denominator use the same frame and co-scale under a similarity. Write **inter-canthal NME** for this adaptation.

The detector-derived $r_{\mathrm{iris}}=\frac14\sum_{j=3}^{6}\|\hat{\mu}_j-\hat{\mu}_1\|_2$ provides a secondary intra-eye scale for diagnostics and features. Label any error divided by it as iris-radius-normalized and declare the detector source of the radius. FFHQ point labels cover indices 0–2, so the primary human-error denominator remains the annotated canthus span. Open/closed localization discrepancies use detector coordinates and should be reported as proxies.

## Location, uncertainty and visibility

LUVLi jointly trains for a 2D landmark location $\hat{\mu}_k$, a full $2\times2$ covariance $\hat{\Sigma}_k$ for the conditional spatial distribution, and a Bernoulli visibility probability $\hat{v}_k\in[0,1]$. It studies Gaussian and Laplacian spatial likelihoods and models visibility explicitly. Its annotation scheme distinguishes unoccluded, self-occluded and externally occluded landmarks. [CVPR paper, model](https://doi.org/10.1109/CVPR42600.2020.00826)

The FittingBox study borrows this distinction post hoc. It freezes the seven-point detector, estimates location using the spatial-softmax mean and characterizes heatmap uncertainty with ERE, covariance and peak structure. The canthi and four iris-box points supply intra-eye scales and geometric consistency cues. A separate visibility estimate is a research target that requires visibility evidence. A narrow heatmap or plausible iris geometry alone supplies no visibility label.
