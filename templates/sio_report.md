# Sea Ice Outlook, $round_title $target_year

**$author, $affiliation**

*Draft generated $today from the arcticWATCH forecast issued for $init_month_name $init_year. Status: $status.*

## Brief description of your outlook

This prediction is made using a transfer operator that is trained to calculate statistical transitions in Arctic sea ice extent from $init_month_name to September. The prediction is initialized in $init_month_name $init_year and predicts a September $target_year sea ice extent of $mean +/- $sd Mkm². This prediction is $trend_word ($trend_diff Mkm²) than that of a linear trend calculated from the September NSIDC Sea Ice Index over the 1979-2014 period.

## Outlook methodology

![](figure1_transfer_operator.png){width=45%}

*The transfer operator:* We train a transfer operator to predict the internal variability of September Arctic sea ice extent. A transfer operator is a statistical model that calculates the probability of a given output state based on the value of the input state (Hoffman et al. 2025). The transfer operator used for this outlook predicts September SIE (output state) from $init_month_name SIE (input state). We apply the following steps to build the transfer operator: (i) bin the input and output metrics ($init_month_name and September SIE) into a number of states; (ii) count the number of input states, Ni; (iii) for each input state, count the number of trajectories in each output state, ni,j; (iv) calculate the probability of transitioning from the ith state to the jth state as pi = ni,j/Ni. Figure 1 shows a summary schematic for this transfer operator.

*Model Inputs:* The total variations in sea ice extent are decomposed into a forced contribution and a residual (internal variability). The model inputs and outputs are in the form of residuals, standardized to zero mean and unit standard deviation.

- *Training:* For the training phase we use sea ice extent from the historical runs of six different models in CMIP6 (models listed below), where the residual is calculated as the difference between each ensemble member and the respective model ensemble mean (the forced contribution).
- *Testing:* The outlook prediction is made using a separate testing data set, where the input is the monthly mean sea ice extent calculated from observations (NSIDC Monthly Sea Ice Index). The forced contribution is different for the 1979-2014 and 2015-$target_year period. For 1979-2014 the forced component is taken to be the weighted mean of the CMIP6 ensemble means, where the weights are based on the number of ensemble members used for each model. The historical CMIP6 runs do not have data past 2014, therefore we use the CMIP6 output of these models from the SSP5-8.5 scenario as the forced component for 2015-$target_year.

*Training Data:* CMIP6 models used to train the transfer operator (Model name \[number of members used in training in brackets\] (number of members used to forced term in testing in parenthesis)): ACCESS-CM2\[10\](10), ACCESS-ESM1-5\[40\](40), CanESM5\[25\](25), IPSL-CM6A\[33\](7), MIROC6\[50\](50), MRI-ESM2-0\[10\](5).

*Model behavior:* The model prediction is sensitive to how the forced contribution (and thus the residual) is calculated. Generally, if the residual is less than one the model has a higher probability of predicting a residual value that is lower than the climatological mean.

*Performance metrics:* We evaluate the performance of this transfer operator by comparing predictions to observations for previous years (1979-2024). We measure skill with a deterministic (anomaly correlation coefficient) and a probabilistic (reliability) metric. The anomaly correlation coefficient (ACC) represents the covariance between the prediction and observation, scaled by the product of their standard deviations. The ACC ranges from -1 to 1, where 1 represents a perfect positive correlation and -1 a perfect negative correlation. The reliability measures the accuracy in the spread of the prediction and indicates how well the forecast probabilities match the observed relative frequencies. Here a reliability of 1 would indicate that the forecast probabilities perfectly match the observed frequencies. This particular transfer operator ($init_month_name to September transition) has the following performance metrics: full signal: ACC = $acc; detrended: ACC = $acc_detrended and Reliability = $reliability.

## SIE Prediction

A transfer operator initialized in $init_month_name $init_year predicts a September $target_year sea ice extent of $mean +/- $sd Mkm². This prediction is represented by the first point in Figure 2, where the other points show predictions of September $target_year SIE initialized in $init_month_name of previous years. We use the first point as our outlook.

![Figure 2. Transfer operator predictions of September $target_year SIE, initialized in $init_month_name of year $target_year-N+1 (x-axis), where N = 1-10 years.](figure2_prediction.png){width=70%}

## Uncertainty / probability

- **Mean,** $mean Mkm²
- **Median,** $median Mkm²
- **Low error bound,** $low Mkm²
- **High error bound,** $high Mkm²
- **Standard deviation,** $sd Mkm²
- **Explanation of basis for uncertainty estimate:** The low and high error bounds represent an α = 95% confidence level. They are calculated as the value where the CDF is equal to: Flow = (1-α)/2 and Fhigh = 1-(1-α)/2.
- **Explanation of post-processing:**
    - *Pre-processing:* The total variations in sea ice extent are decomposed into a forced contribution and a residual (internal variability). The model inputs and outputs are in the form of residuals, standardized to zero mean and one unit standard deviation. For pre-processing we: (i) calculate forced component; (ii) calculate the residual as the total signal minus forced component; (iii) divide the residual by the standard deviation.
    - *Post-processing:* The model output is a probability distribution based on bins defined during model training. The overall mean prediction is the expected value, μ = Σ x\*P(x), where x is the bin value and P(x) the bin probability. The standard deviation is calculated as σ = sqrt(Σ (x-μ)²\*P(x)). This is still in the form of a ***standardized residual***, therefore we apply post-processing: (i) un-standardize (multiply by the standard deviation of the residuals); (ii) add the forced component back in. We use the $init_month_name forcing value for pre-processing, and the September forcing for the post-processing.

## Difference from September linear trend

We calculated the linear trend from the September NSIDC Sea Ice Index over the 1979-2014 period because the training data for our model did not extend past 2014. This linear trend predicts September $target_year SIE to be: $linear Mkm². The difference between our prediction ($mean Mkm²) and the September linear trend is: $trend_diff Mkm².

## Further Insights

$insights

## References

Hoffman, L., Massonnet, F., & Sticker, A. (2025). Probabilistic forecasts of September Arctic sea ice extent at the interannual timescale with data-driven statistical models. Journal of Geophysical Research: Machine Learning and Computation, 2, e2025JH000669. https://doi.org/10.1029/2025JH000669

Fetterer, F., Knowles, K., Meier, W. N., Savoie, M., Windnagel, A. K. & Stafford, T. (2025). Sea Ice Index, Version 4 [Data Set]. Boulder, Colorado USA. National Snow and Ice Data Center. https://doi.org/10.7265/a98x-0f50. Date Accessed $accessed.

Notz, D., Jahn, A., Holland, M., Hunke, E., Massonnet, F., Stroeve, J., Tremblay, B., and Vancoppenolle, M.: The CMIP6 Sea-Ice Model Intercomparison Project (SIMIP): understanding sea ice through climate-model simulations, Geosci. Model Dev., 9, 3427–3446, https://doi.org/10.5194/gmd-9-3427-2016, 2016.
