# MATH F432 Applied Statistical Methods: Assignment

Venya Lal (2024A7PS0318U), BITS Pilani, Dubai Campus.

## Questions

1. Multiple regression: Which property characteristics explain the registered sale price of Dubai residential property in 2025? The script also compares the sample mean with the regression estimator of the population mean price.
2. Forecasting: Which components make up Dubai's monthly mean temperature? Is the trend since 2010 significant? What is the forecast for the next 12 months?

## Data

- Topic 1: Dubai Land Department sale transactions, originally published on Dubai Pulse (`dld_transactions-open`). The analysis uses the public CC-BY-4.0 mirror at <https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions>. The raw file is not stored in this repository. Download it with:

  ```
  mkdir -p data/dld_raw
  curl -L -o data/dld_raw/dld_sales_transactions.parquet \
    https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions/resolve/main/dld_sales_transactions.parquet
  ```

  The sample drawn by the script (n = 1,500, seed 432) is saved as `data/topic1_sample.csv`.
- Topic 2: Daily mean 2 m temperature for Dubai (25.20 N, 55.27 E), January 2010 to October 2026, from the Open-Meteo Historical Weather API (ERA5 reanalysis). It is stored as `data/dubai_daily_temp_openmeteo.csv` and can be downloaded again with:

  ```
  curl -o data/dubai_daily_temp_openmeteo.csv "https://archive-api.open-meteo.com/v1/archive?latitude=25.2048&longitude=55.2708&start_date=2010-01-01&end_date=2026-10-31&daily=temperature_2m_mean&timezone=Asia%2FDubai&format=csv"
  ```

## How to run

```
pip install -r requirements.txt
python3 topic1.py
python3 topic2.py
python3 make_report.py "<link to this repository>"
```

`topic1.py` and `topic2.py` write their tables and figures to `out/`. `make_report.py` builds the PDF report from those outputs, and it needs Google Chrome installed to print the PDF.
