# Final Project Proposal-NYC Taxi Trips — When, Where, How Much, and What Next?

**GitHub Repo URL**: TODO
* **Team members**:
  * Contact person: allenzho@andrew.cmu.edu
  * xinyilu2@andrew.cmu.edu
  * TODO@andrew.cmu.edu
  * TODO@andrew.cmu.edu

Taxi trips often encode rich insights that could inform us about various aspects of the complex urban environment, from economic activities to human behavior, and from transportation policies to civil engineering. The Taxi & Limousine Commission (TLC) records data, which are now publicly available, provide rich and granular information on these trips with an extended time window, which will enable us to answer the following research questions:
We want to use the NYC Taxi & Limousine Commission (TLC) trip record data to answer a set of questions about how New York moves: **when do trips happen, where do they concentrate, how much do people actually pay (and tip), and whether we can predict the cost and timing of a ride from what we know at pickup.** Our plan is to keep the scope real, build everything in a Streamlit app, and lean on a couple of sensible outside datasets (mainly weather and geography) to give the numbers some context.

## Main Dataset

The TLC publishes [monthly trip file](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page/) for Yellow and Green taxis, For-Hire Vehicles (FHV), and the High-Volume FHV services (e.g., Uber, Lyft). These files include pickup and drop-off timestamps, pickup/drop-off locations keyed by TLC “taxi zone” IDs, trip distance, and itemized fare components. The data are posted as Parquet files.
Given the exceptional scale of the dataset, we will restrict the timeframe by which we analyze the dataset to ensure efficient processing and model evaluation.


## Augmenting Datasets
The same TLC page links a Taxi Zone Lookup CSV (mapping LocationIDs to zone/borough names) and the Taxi Zone shapefile so we can actually put trips on a map.
We’ll also add hourly weather (temperature, precipitation, snowfall, wind) for NYC, because weather obviously messes with both demand and travel time. We can pull this from [Meteostat](https://anvilproject.org/guides/content/creating-links/) using Python APIs and join on pickup timestamp floored to the hour.

### Analysis

We’re organizing the project around four parts that also map to four tabs in Streamlit.
Temporal Analysis (When)
We want to show the rhythms of the city: hourly/weekly seasonality in pickups, how trip duration shifts through the day, and whether 2025 looks different from 2024. We’ll compute pickup counts per hour, median trip distance/duration per hour, and then display time-of-week heatmaps (hour × weekday) so the “rush” jumps out visually. We’ll also group duration with regard to weather.
Spatial Analysis (Where)
We’ll build choropleth maps by taxi zone for pickups and drop-offs, plus an origin-destination matrix that shows the top flows between zone pairs. A corresponding line plot can illustrate the flows on the map. For travel time, we’ll color zones by median trip duration for trips leaving that zone, which effectively highlights bottleneck origins when the city clogs up.
Economic Analysis (How Much)
We’ll look at total_amount and its breakdown: base fare, surcharges, tolls, tips, and (in 2025) the CBD congestion fee. The first cut is simple distributions: what do people usually pay, how fat are the tails, and how do tips vary by payment type and hour. We’ll compare 2024 vs 2025 in the same zones/time windows to see if the congestion fee makes a difference.
Prediction (What Next)
We’ll try two supervised tasks: predict trip duration (or equivalently the drop-off timestamp) and predict total cost at pickup time. The features are: pickup timestamp, pickup/drop-off zone IDs, and weather. For modeling, we’ll start with baselines: linear regression for cost (on log-transformed total to tame the skew) and a regularized linear or Poisson regression for duration. Then we’ll try tree-based models (Gradient Boosted Trees like XGBoost/LightGBM) because they handle categorical interactions quite well once we encode zones.


### Visualization

We’ll ship an app with four tabs named exactly after our four parts: Temporal, Spatial, Economic, and Prediction. On the first three, it’s mostly interactive filters on month(s), hour/day sliders, and zone selectors, feeding time series and maps. The Prediction tab will have a small form: select pickup time and zone, a destination zone, and the app will return a predicted total and expected drop-off time with a simple uncertainty band.

### Conclusion

We’re going to use the TLC trip records to show when and where New York rides happen, how the money breaks down (including the new congestion fee), and whether we can predict the price and timing of a ride based just on the pickup time, place, and weather. And we’ll package all of it into an interactive Streamlit app.
