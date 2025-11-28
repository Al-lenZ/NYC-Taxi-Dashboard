# Final Project Report

**Video URL**: TODO

Short (~250 words) abstract of the concrete data science problem and how the solutions addresses the problem.

## Asbtract (maybe not needed? If not can incorporate into intro)
Large metropolitan transportation systems generate large volumes of mobility data, but the scale and complexity of these datasets make it challenging to extract insights that can meaningfully inform policy, planning, and decision-making. In New York City, the Taxi & Limousine Commission (TLC) publishes detailed trip-level records for millions of taxi and for-hire vehicle rides each month. These records encode important information about human movement, pricing,and congestion, yet they remain underutilized without tools that make them interpretable and actionable. This project addresses the data science problem of understanding when, where, and how taxi travel occurs in NYC, and whether trip duration and cost can be predicted at the time of pickup.

We incorporate a two-year TLC trip data subset with weather conditions and geographic zone boundaries to ensure balance on generalizability and data immensity, then clean features related to trip timing, distance, fare components, and speed. Using temporal and spatial analysis, we identify weekly and hourly demand trends, reveal zone-level pickup and drop-off hotspots, and measure how weather influences travel behavior. Economic analysis decomposes total fares, highlighting tipping patterns, especially those under less-desried weather conditions. To address the predictive component of the problem, we train baseline linear models and gradient-boosted tree models to estimate both trip duration and total fare based on pickup time, pickup and drop-off zones, and weather. All results are presented through an interactive Streamlit dashboard that enables users to explore trends, maps, and predictions dynamically.


## Introduction
Understanding how people move through major cities is an integral part of designing efficient, equitable, and accessible urban transportation systems. In particular, pattens in taxi behavior reveals mobility demand peaks, where congestion intensifies, and how external factors like weather and policy might reshape urban transportation dynamics. Nonetheless, despite the richness of the dataset, its large volume and complexity requires careful handling and thoughtful visualizations. 

This project tackles the data science challenge of extracting insights of large-scale TLC trip records. Using multi-year data enriched with weather and geography, we aim to answer four core questions: When do people ride taxis? Where are rides concentrated? How much do riders pay and tip? And can we predict trip duration and cost from information available at pickup time? Addressing these questions requires several thoroughly involved tasks, including temporal and spatial trend analysis, economic breakdown of fare components, and supervised machine learning for prediction.

## Related Work
It has been estimated that on average yellow and green taxis make about 350,000 to 450,000 trips a day in New York.[1] The TLC dataset also includes rich fields detailing these trips: pickup/drop-off zones, timestamps, trip distances, and thorough breakdowns of various fare components such as tolls or congestion surcharges.[2] In view of the size and granularity of the data, various work has been conducted to study the city's taxi demand affected various factors:

One study investigates the effect of post-COVID-19 pandemic effect on traxi demands in New York. The researchers deployed a Geographically and Temporally Weighted Regression (GTWR) model to quantify the impact mechanisms from factors like COVID-19 case rates and population density. Through spatial, temporal and economic analyses on the model results, researchers revealed strong correlation of taxi demands with the virus and health care concerns.[3]

Another research scrutinizes pickup distributions across various service types in five boroughs of NYC.It used both regression and gradient boost methods to predict the demand of service type given an one hour time window.[4]

While there has been studies investigating on the subject, they are not without their constraints. And it is what motivates our design:

Previous studies mainly landed on coarser levels such as borough-level predictions. Our approach intends to incorporate finer grain zone-level spatial and hour-level temporal analyses, with inclusion of fare factors. 

Few previous works was made interactive nor explorative in nature. In contrast we aim to visulaize analyses in a more interactuve manner through our Streamlit dasboard to reveal insights at multiple levels. 



## Methods

## Results

## Discussion

## Future Work

### Reference

[1] Taxis of New York City. Wikipedia. Available at: https://en.wikipedia.org/wiki/Taxis_of_New_York_City

[2] TLC Trip Record Data. New York City Taxi & Limousine Commission (TLC). Available at: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

[3] Zhang, Y. et al. Exploring spatio-temporal impact of COVID-19 on citywide taxi demand: A case study of New York City. PMC (2024). Available at: https://pmc.ncbi.nlm.nih.gov/articles/PMC11020838/

[4] Córdova, D., et al. Analysis and prediction of New York City taxi and Uber demands. 2023. Available at: https://www.redalyc.org/journal/474/47480084015/html/