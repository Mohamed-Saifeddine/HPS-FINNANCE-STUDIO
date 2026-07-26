from django.core.management.base import BaseCommand

from documents.models import MarketData
from documents.services.market_data import fetch_market_snapshot


class Command(BaseCommand):
    help = "Scrape a live HPS market-data snapshot (price, market cap, beta...) from stockanalysis.com."

    def handle(self, *args, **options):
        snapshot = fetch_market_snapshot()
        row = MarketData.objects.create(**snapshot)
        self.stdout.write(self.style.SUCCESS(
            f"Saved snapshot #{row.id}: {row.price} {row.currency}, "
            f"market cap {row.market_cap:,.0f}, beta {row.beta}"
        ))
