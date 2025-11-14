# NYC Taxi Trips — When, Where, How Much, and What Next?

**GitHub Repo URL**: https://github.com/CMU-IDS-Fall-2025/final-project-f25-tlc-trip-team.git

## Motivation
Taxi trips often encode rich insights that could inform us about various aspects of the complex urban environment, from economic activities to human behavior, and from transportation policies to civil engineering. Therefore we aimed to find a dataset that 1)contains sufficient entries to accurately represent the massive taxi routines, 2)publicly available, and 3)spans a large enough time window to exhibit temporal trend/development.

We want to use the NYC Taxi & Limousine Commission (TLC) trip record data to answer a set of questions about how New York moves: when do trips happen, where do they concentrate, how much do people actually pay (and tip), and whether we can predict the cost and timing of a ride from what we know at pickup. Our plan is to keep the scope real, build everything in a Streamlit app, and lean on a couple of sensible outside datasets (mainly weather and geography) to give the numbers some context.

## Main Dataset

The TLC publishes [monthly trip file](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page/) for Yellow and Green taxis, For-Hire Vehicles (FHV), and the High-Volume FHV services (e.g., Uber, Lyft). These files include pickup and drop-off timestamps, pickup/drop-off locations keyed by TLC “taxi zone” IDs, trip distance, and itemized fare components. The data are posted as Parquet files.

Given the exceptional scale of the dataset, we will restrict the timeframe by which we analyze the dataset to ensure efficient processing and model evaluation.

## Augmenting Datasets

The same TLC page links a Taxi Zone Lookup CSV (mapping LocationIDs to zone/borough names) and the Taxi Zone shapefile so we can actually put trips on a map.

We’ll also add hourly weather (temperature, precipitation, snowfall, wind) for NYC, because weather obviously messes with both demand and travel time. We can pull this from [Meteostat](https://dev.meteostat.net/bulk/) using Python APIs and join on pickup timestamp floored to the hour.

## Research Questions and Analysis

We’re organizing the project around four parts that also map to four tabs in Streamlit.

### Temporal Analysis (When)

We want to show the rhythms of the city: hourly/weekly seasonality in pickups, how trip duration shifts through the day, and whether 2025 looks different from 2024. We’ll compute pickup counts per hour, median trip distance/duration per hour, and then display time-of-week heatmaps (hour × weekday) so the “rush” jumps out visually. We’ll also group duration with regard to weather.

### Spatial Analysis (Where)

We’ll build choropleth maps by taxi zone for pickups and drop-offs, plus an origin-destination matrix that shows the top flows between zone pairs. A corresponding line plot can illustrate the flows on the map. For travel time, we’ll color zones by median trip duration for trips leaving that zone, which effectively highlights bottleneck origins when the city clogs up.

### Economic Analysis (How Much)

We’ll look at the total amount and its breakdown, such as base fare, surcharges, tolls, tips, and (in 2025) the CBD congestion fee, to check out what do people usually pay, how fat are the tails, and how tips vary by payment type and hour. We’ll compare 2024 vs 2025 in the same zones/time windows to see if the congestion fee makes a difference.

### Prediction (What Next)

We’ll try two supervised tasks: predict trip duration (or equivalently the drop-off timestamp) and predict total cost at pickup time. The features include pickup timestamp, pickup/drop-off zone IDs, and weather. For modeling, we’ll start with baselines: linear regression for cost (on log-transformed total to tame the skew) and a regularized linear or Poisson regression for duration. Then we’ll try tree-based models (Gradient Boosted Trees like XGBoost/LightGBM) because they handle categorical interactions quite well once we encode zones.

## Visualization

We’ll ship an app with four tabs named exactly after our four parts: Temporal, Spatial, Economic, and Prediction. On the first three, there will be figures and maps with interactive filters on month(s), hour/day sliders, and zone selectors. The Prediction tab will have a small form to select pickup time, pickup zone, destination zone, and the app will return a predicted total and expected drop-off time with a simple uncertainty band.

## Conclusion

We’re going to use the TLC trip records to show when and where New York rides happen, how the money breaks down (including the new congestion fee), and whether we can predict the price and timing of a ride based just on the pickup time, place, and weather. And we’ll package all of it into an interactive Streamlit app.

## Sketches and Data Analysis

### Data Processing

Our first step was data cleaning. Our approach comprise of the following steps: First we removed missing values, or replace those with the column median for certain fields like the passenger count. Next new quantities were derived from the existing fields, including the trip duration, the avg speed, and whether the trip occured in a weekday. Weather data were also incorporated at this stage. Trip payment types were mapped to corresponding texts for better interepretability. Finally, we bounded most numerical columns with reasonable ranges to count for faulty entries or outliers.

We have also conducted substantial EDA. However, considering the size of the entire dataset, we sampled for 1 month of trip data for EDA and sketches. For instance, we have explored distributions of duration of trips, which appears to be a skewed distribution:

![duration distribution](images/Duration%20Distribution.png)

Or the distribution of different kinds of monetary amount:

![money distribution](images/Money%20distribution.png)

The majority of monetary amounts all under the $50 range, which is expected.

We have also investigated trip counts with respect to pick-up hours:

![hourly pickup](images/Hourly%20pickup.png)

For the auxillary weather data, we took a look at the effect of rain fall on different fields such as tip amount and trip duration:

![rainfall_effect](images/rainfall_effect.png)

This is rather interesting because tip amount has decreased in the presence of rainfall, whereas the average speed of the trip went up.

Lastly we have also made explorations on the count of trips per TLC picup zone, and a heatmap of pickups by hour and weekdays:

![pickup_zones](images/pickup%20zones.png)
![heatmap](images/pickup%20hour%20heatmap.png)

For more explorations we have made, please see the [notebook](nyc_taxi_eda.ipynb). We are only showing a handful of them above.

### System Design

[Sketches](sketches.pdf). The Streamlit app will have four tabs matching our analysis: Temporal, Spatial, Economic, and Prediction. Each tab shares a common sidebar for filtering by year/month, hour/weekday, and zones. Users can set time ranges, select zones, and toggle service types (Yellow/Green). See also [Visualization](#visualization).
