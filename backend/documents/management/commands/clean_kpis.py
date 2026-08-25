"""Clean FinancialMetric rows.

The evaluation revealed that revenue / net_income / equity are largely trustworthy,
but a minority of rows are corrupt: out-of-band values (a 94-billion "assets" from
fused columns), a temporal outlier (2015 assets = 119M among ~400-660M neighbours),
and a systematic "liabilities = total assets" confusion (the extractor grabbed
"Total Passif", which equals total assets, instead of the actual debt).

This command flags such rows against transparent rules and, with --apply, marks
them reliable=False. It NEVER fabricates a value (no invented "assets - equity"
liabilities): consistent with the project rule, a missing figure is safer than a
wrong one.

Default is a DRY RUN — it prints what it *would* delete and changes nothing.
Pass --apply to mark rows unreliable. Changes are reversible via --reset.
"""

import re
import statistics
from collections import defaultdict

from django.core.management.base import BaseCommand

from documents.models import FinancialMetric
from documents.services.agent.kpi_extraction import quote_confirms_value


def _median(values):
    return statistics.median(values) if values else 0.0

# Realistic magnitude bands for HPS (revenue is ~150M-1.2B MAD). A value outside its
# band is a bad extraction (fused columns, a per-share figure, a mis-read cell).
BANDS = {
    "revenue":     (100_000_000, 2_000_000_000),
    "net_income":  (10_000_000,    400_000_000),
    "ebitda":      (10_000_000,    600_000_000),
    "ebit":        (10_000_000,    600_000_000),
    "assets":      (100_000_000, 5_000_000_000),
    "liabilities": (10_000_000,  5_000_000_000),
    "equity":      (50_000_000,  2_000_000_000),
    "cash_flow":   (5_000_000,     500_000_000),
    # Balance-sheet sub-posts use the same MAD scale as the totals.  Without
    # explicit bounds, a value stated as 175.5 MMAD could be misread as
    # 17.5 B MAD and still pass the generic default band.
    "cash":        (1_000_000,    1_000_000_000),
    "current_assets": (10_000_000, 5_000_000_000),
    "current_liabilities": (10_000_000, 5_000_000_000),
    "retained_earnings": (1_000_000, 2_000_000_000),
}

# Temporal-outlier thresholds, applied only AFTER the high-confidence deletes so the
# reference is computed on clean survivors (not on the corruption we're removing).
#  - a NON-best duplicate (another value exists for that year) is dropped past DUP_TOL;
#  - a LONE value (only one for that year) is dropped only if EXTREME — we never delete
#    the sole evidence for a year on a thin signal.
DUP_TOL = 0.40
EXTREME_TOL = 0.85
NEIGHBOUR_SPAN = 3  # look at [year-3 .. year+3]


class Command(BaseCommand):
    help = "Flag corrupt KPI rows (dry-run by default, --apply marks reliable=False)."

    def add_arguments(self, parser):
        parser.add_argument("--apply", action="store_true",
                            help="Mark the flagged rows reliable=False (default: dry run).")
        parser.add_argument("--reset", action="store_true",
                            help="Restore ALL rows to reliable=True and exit (undo a clean).")

    def handle(self, *args, **options):
        if options["reset"]:
            n = FinancialMetric.objects.filter(reliable=False).update(reliable=True, quality_note="")
            self.stdout.write(self.style.SUCCESS(f"{n} lignes ré-activées (reliable=True)."))
            return

        llm_rows = list(
            FinancialMetric.objects.filter(extraction_method="llm").select_related("document")
        )
        regex_rows = list(
            FinancialMetric.objects.filter(extraction_method="regex", reliable=True).select_related("document")
        )
        flagged = {}  # row.id -> reason

        # Legacy regex rows were created before the citation/value validation
        # existed. They remain in the DB for traceability, but should not be used
        # as reliable ground truth unless someone manually revalidates them.
        for r in regex_rows:
            flagged[r.id] = "legacy regex v1 non validée"

        # An LLM KPI is only auditable if it has a page and a quote that contains
        # the accepted value. Missing page/quote means the user cannot verify it
        # from the evidence panel or in the original PDF.
        for r in llm_rows:
            if not r.source_text or r.page_reference is None or r.page_reference <= 0:
                flagged[r.id] = "preuve incomplète (page/citation manquante)"
            elif not quote_confirms_value(float(r.value), r.source_text):
                flagged[r.id] = "citation ne confirme pas la valeur"

        # --- Pass 1: high-confidence deletes (band + Total-Passif confusion) --- #
        assets_by_year = defaultdict(set)
        for r in llm_rows:
            if r.id not in flagged and r.metric_name == "assets" and self._in_band(r):
                assets_by_year[r.year].add(float(r.value))

        for r in llm_rows:
            if r.id in flagged:
                continue
            label_issue = self._label_issue(r)
            if label_issue:
                flagged[r.id] = label_issue
            elif not self._in_band(r):
                flagged[r.id] = "hors bande de plausibilité"
            elif r.metric_name == "liabilities" and float(r.value) in assets_by_year.get(r.year, set()):
                flagged[r.id] = "= actifs (confusion « Total Passif »)"

        # --- Pass 2: temporal outliers, judged on the SURVIVORS of pass 1 ----- #
        survivors = [r for r in llm_rows if r.id not in flagged]
        ref_by = defaultdict(list)  # (metric, year) -> [values]
        for r in survivors:
            ref_by[(r.metric_name, r.year)].append(float(r.value))
        median_by = {k: _median(v) for k, v in ref_by.items()}

        groups = defaultdict(list)  # (metric, year) -> [rows]
        for r in survivors:
            groups[(r.metric_name, r.year)].append(r)

        for (metric, year), grp in groups.items():
            neigh = [
                median_by[(metric, y)]
                for y in range(year - NEIGHBOUR_SPAN, year + NEIGHBOUR_SPAN + 1)
                if y != year and (metric, y) in median_by
            ]
            if not neigh:
                continue  # no trustworthy reference -> leave the year untouched

            # A genuine loss is expected to be far from a run of positive
            # profits. Do not erase it just because a temporal median cannot
            # represent a sign change.
            if metric in {"net_income", "ebit"} and any(float(r.value) < 0 for r in grp):
                continue

            # Acquisitions and refinancing can create a real step change in
            # financial debt. An explicitly labelled debt line is stronger
            # evidence than a trend-based outlier rule.
            if metric == "liabilities" and any(
                re.search(r"dette|debt|emprunt|financing", (r.source_text or "").lower())
                for r in grp
            ):
                continue

            ref = _median(neigh)
            if ref <= 0:
                continue
            # The candidate closest to the neighbour trend is the keeper.
            keeper = min(grp, key=lambda r: abs(float(r.value) - ref))
            multi = len(grp) > 1
            for r in grp:
                if r is keeper:
                    # The sole/best value is dropped only if it is extreme AND alone.
                    if multi:
                        continue
                    dev = abs(float(r.value) - ref) / ref
                    if dev > EXTREME_TOL:
                        flagged[r.id] = f"écart temporel {dev:.0%} vs voisins (~{ref:,.0f})"
                    continue
                dev = abs(float(r.value) - ref) / ref
                if dev > DUP_TOL:  # a competing duplicate far from trend
                    flagged[r.id] = f"écart temporel {dev:.0%} vs voisins (~{ref:,.0f})"

        all_rows = llm_rows + regex_rows
        flagged_rows = [(r, flagged[r.id]) for r in all_rows if r.id in flagged]
        self._report(llm_rows, regex_rows, flagged_rows, options["apply"])

    # --- rules -------------------------------------------------------------- #
    def _in_band(self, r):
        # Compare the MAGNITUDE, not the raw signed value: ebit (and in theory
        # net_income) can be a genuine loss, e.g. a real -13.3M "Résultat
        # d'exploitation" HPS reported for 2011 — the band describes a
        # plausible SIZE, not a sign constraint, and comparing the raw value
        # against a positive-only band would reject a legitimate loss.
        lo, hi = BANDS.get(r.metric_name, (0, float("inf")))
        return lo <= abs(float(r.value)) <= hi

    def _label_issue(self, r):
        quote = (r.source_text or "").lower()
        # Structured-table cells sometimes come through with NO whitespace at all
        # ("ACTIFCIRCULANT | 1582915000") depending on how the PDF table columns
        # were parsed — a plain "actif circulant" substring check silently misses
        # those. Also strip all whitespace, not just collapse it, and match
        # against THAT, so "actif circulant" and "actifcirculant" both hit.
        compact = " ".join(quote.replace("'", " ").split())
        glued = re.sub(r"\s+", "", compact)
        if r.metric_name == "assets":
            if "totaldupassif" in glued or "totalpassif" in glued or "totalliabilities" in glued:
                return "libellé incompatible avec assets (Total Passif / Total Liabilities)"
            if "currentassets" in glued or "actifcirculant" in glued:
                return "actifs partiels (current assets/actif circulant), pas total actifs"
            if "actifimmobilise" in glued or "fixedassets" in glued:
                return "actifs partiels (actif immobilisé), pas total actifs"
        if r.metric_name == "liabilities":
            if "passifcirculant" in glued or "currentliabilities" in glued:
                return "passifs partiels (passif circulant), pas dettes/passifs totaux"
            if "totaldupassif" in glued or "totalpassif" in glued:
                return "Total Passif = capitaux propres + dettes, pas liabilities"
            if "réserves" in glued or "reserves" in glued:
                return "libellé de capitaux propres/réserves, pas liabilities"
        if r.metric_name == "revenue":
            # Found live: a 2023 "revenue" row was actually "Of which regular
            # revenue & recurring revenue" — a SUBSET of total revenue, not the
            # total — and the wrong (much lower) figure sat reliable=True for
            # most of this session, silently distorting net_margin and every
            # YoY comparison touching 2023.
            if "ofwhich" in glued or "dont" in glued:
                return "sous-ensemble (ex. revenus récurrents), pas le CA total"
        return None

    # --- output ------------------------------------------------------------- #
    def _report(self, llm_rows, regex_rows, flagged, apply):
        self.stdout.write(self.style.HTTP_INFO(
            f"\n{len(llm_rows)} lignes LLM + {len(regex_rows)} lignes regex fiables examinées "
            f"— {len(flagged)} à marquer unreliable :\n"
        ))
        for r, reason in sorted(flagged, key=lambda x: (x[0].extraction_method, x[0].metric_name, x[0].year)):
            self.stdout.write(
                f"  ⛔ {r.extraction_method:8} {r.metric_name:24} {r.year}  "
                f"{float(r.value):>18,.0f}  [p{r.page_reference}]  → {reason}"
            )
        if apply:
            for r, reason in flagged:
                FinancialMetric.objects.filter(id=r.id).update(reliable=False, quality_note=reason)
            self.stdout.write(self.style.SUCCESS(
                f"\n{len(flagged)} lignes marquées reliable=False (rien supprimé, réversible "
                f"via --reset). Reconstruis le benchmark : python manage.py build_benchmark --clear"
            ))
        else:
            self.stdout.write(self.style.WARNING(
                "\n[DRY RUN] Aucune modification. Relance avec --apply pour marquer (pas supprimer)."
            ))
