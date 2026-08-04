#!/bin/bash
# Hourly market-data snapshot — installed via crontab (see README §6).
# Each run appends one MarketData row (never overwrites), so an hourly cadence
# builds up the price history needed for a real day-over-day variation and
# sparkline, which a single on-demand scrape can never provide on its own.
cd /Users/omisse1/HPS-FINNANCE-STUDIO/backend || exit 1
source venv/bin/activate
python manage.py scrape_market_data >> /Users/omisse1/HPS-FINNANCE-STUDIO/scripts/scrape_market_data_cron.log 2>&1
