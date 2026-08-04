"""Targeted, metric-by-metric re-extraction for KPIs the bulk pass missed or
got wrong (see clean_kpis.py's reliable=False rows).

extract_kpi.py asks for 8 metrics from ONE generic search per document; for a
metric whose correct line item is easy to confuse with a nearby one (e.g.
"liabilities" vs "Total Passif"), the retrieved context often just doesn't
contain the right line at all. This command instead runs, PER metric, a
search query written for that metric specifically, then a single-figure
extraction (reusing tools.py::_extract_figure, the same function already
proven live in financial_series_tool) — same decompose-to-reduce-ambiguity
idea as that tool, but persisted to FinancialMetric instead of answered live.

Every accepted value is re-checked against the same label traps clean_kpis.py
flags (Total Passif / passif circulant / réserves for liabilities; Total
Passif / actif circulant for assets) BEFORE being written — trusting the
prompt once already produced the corrupted rows this command exists to fix.
"""

import re

from django.core.management.base import BaseCommand

from documents.models import Document, FinancialMetric
from documents.services.agent.tools import _extract_figure, _FINANCIAL_SECTIONS
from documents.services.retrieval import HybridRetriever

# metric -> (retrieval query, natural-language description passed to the LLM)
METRIC_SPEC = {
    "liabilities": (
        "dettes financières totales emprunts endettement net total des dettes",
        "le total des dettes financières (emprunts et dettes portant intérêt, "
        "EXCLUANT les capitaux propres et EXCLUANT le \"Total Passif\" qui est "
        "le total du bilan)",
    ),
    "assets": (
        "total de l'actif total des actifs bilan",
        "le total de l'actif du bilan (total actif, pas l'actif circulant seul)",
    ),
    "equity": (
        "capitaux propres consolidés fonds propres total",
        "le total des capitaux propres consolidés (fonds propres), PAS le \"Total "
        "Passif\" (qui inclut aussi les dettes)",
    ),
    "revenue": (
        "chiffre d'affaires consolidé produits d'exploitation ventes",
        "le chiffre d'affaires consolidé (produits d'exploitation / ventes du "
        "groupe), PAS le résultat net ni une marge",
    ),
    "net_income": (
        "résultat net consolidé bénéfice net de l'exercice",
        "le résultat net consolidé de l'ensemble pour l'exercice, PAS le résultat "
        "d'exploitation ni le résultat courant",
    ),
    "ebit": (
        "résultat d'exploitation operating profit",
        "le résultat d'exploitation (EBIT / operating profit), PAS le résultat net "
        "ni le résultat courant",
    ),
    "depreciation_amortization": (
        "dotations d'exploitation dotations aux amortissements",
        "les dotations d'exploitation / dotations aux amortissements (une charge "
        "du compte de résultat, valeur positive)",
    ),
    "cash_flow": (
        "flux de trésorerie net flux net généré par l'activité tableau de financement",
        "le flux de trésorerie net généré par l'activité (flux d'exploitation), en MAD",
    ),
    "cash": (
        "trésorerie et équivalents de trésorerie disponibilités trésorerie actif",
        "la trésorerie et équivalents de trésorerie (disponibilités en caisse et en "
        "banque) À L'ACTIF DU BILAN — un solde à un instant T, PAS un flux de "
        "trésorerie sur l'année",
    ),
    "current_assets": (
        "actif circulant total stocks créances clients trésorerie",
        "le TOTAL de l'actif circulant du bilan (stocks + créances + trésorerie à "
        "court terme), PAS le total de l'actif du bilan entier, PAS l'actif immobilisé",
    ),
    "current_liabilities": (
        "passif circulant total dettes fournisseurs dettes court terme",
        "le TOTAL du passif circulant du bilan (dettes fournisseurs, dettes fiscales "
        "et sociales, autres dettes à court terme), PAS le total du passif du bilan "
        "entier, PAS les dettes financières à long terme",
    ),
    "retained_earnings": (
        "réserves consolidées report à nouveau",
        "les réserves consolidées / report à nouveau (part des capitaux propres "
        "accumulée par les résultats des exercices PASSÉS), PAS le résultat net de "
        "l'exercice en cours, PAS le total des capitaux propres",
    ),
}

# Same trap labels clean_kpis._label_issue checks for, applied here BEFORE
# writing rather than after — reject at the source instead of flag afterward.
# Metrics with no documented real-world confusion get an empty list rather than
# a guessed-at pattern (a rule with no evidence behind it is as likely to
# reject a good value as catch a bad one).
_REJECT_PATTERNS = {
    "liabilities": [r"total\s*du\s*passif", r"total\s*passif", r"passif\s*circulant",
                    r"r[ée]serves?\b"],
    "assets": [r"total\s*du\s*passif", r"total\s*passif", r"actif\s*circulant",
               r"current\s*assets", r"actif\s*immobilis[ée]", r"fixed\s*assets"],
    "equity": [r"total\s*du\s*passif", r"total\s*passif"],
    # "Of which regular/recurring revenue" is a SUBSET of total revenue, not
    # the total — found live in an already-written 2023 row (808.6M instead
    # of the real ~1.19B), which silently distorted net_margin for that year.
    "revenue": [r"of\s*which", r"\bdont\b"],
    # "perte" (loss): found live — a quote literally said "une perte nette
    # consolidée de KMAD 47 527" but the model returned +47,527,000, dropping
    # the negative sign. Rather than guess-correct the sign, reject and leave
    # the year unknown — a wrong-signed profit/loss is a worse error than a gap.
    "net_income": [r"resultat\s*d'exploitation", r"résultat\s*d'exploitation", r"résultat\s*courant",
                   r"\bperte\b"],
    # "Produits d'Exploitation" (operating REVENUE/proceeds) is a different line
    # from "Résultat d'Exploitation" (operating RESULT/profit) — found live: two
    # years pulled a "Produits d'Exploitation" figure ~10x too large for a
    # plausible EBIT, because both share the "Exploitation" word.
    "ebit": [r"résultat\s*net", r"resultat\s*net", r"résultat\s*courant",
             r"produits\s*d'exploitation", r"produits\s*d exploitation"],
    "depreciation_amortization": [],
    # "Capacité d'autofinancement" (CAF) and "fonds de roulement" are real but
    # DIFFERENT accounting concepts from operating cash flow (CAF ignores the
    # change in working capital; fonds de roulement is a balance-sheet
    # solvency measure, not a flow) — found live: a search for cash_flow
    # pulled both, plausible-looking and correctly digit-matched, but for the
    # wrong concept entirely.
    "cash_flow": [r"capacit[ée]s?\s*d'autofinancement", r"fonds\s*de\s*roulement",
                  r"résultat\s*net", r"resultat\s*net"],
    # "flux de trésorerie" (a FLOW over the year) is a different thing from a
    # cash BALANCE at year-end — the two are easy to conflate since both say
    # "trésorerie".
    "cash": [r"flux\s*de\s*tr[ée]sorerie", r"capacit[ée]s?\s*d'autofinancement",
             r"actif\s*circulant", r"current\s*assets"],
    "current_assets": [r"total\s*du\s*passif", r"total\s*passif",
                        r"actif\s*immobilis[ée]", r"fixed\s*assets"],
    "current_liabilities": [r"total\s*de\s*l'actif", r"dettes?\s*financi[èe]res?",
                             r"emprunts?"],
    "retained_earnings": [r"r[ée]sultat\s*net\s*de\s*l'exercice", r"total\s*des?\s*capitaux\s*propres"],
}

# Some metrics are ambiguous enough (partial vs total, flow vs balance) that a
# plausible, digit-confirmed value still isn't trustworthy unless the quote
# itself names the SPECIFIC concept — accept only then, rather than trusting
# an unlabelled or generically-labelled number just because it's plausible.
_REQUIRE_LABEL = {
    "cash_flow": [r"flux\s*de\s*tr[ée]sorerie", r"cash\s*[- ]?flow"],
    "current_assets": [r"actif\s*circulant", r"current\s*assets"],
    "current_liabilities": [r"passif\s*circulant", r"current\s*liabilities"],
    "cash": [r"disponibilit[ée]s", r"tr[ée]sorerie", r"cash\s*(and|&)?\s*equivalents?"],
}

# A quote citing a different currency means the LLM mis-scaled or mis-read a
# foreign-denominated line (a real case found: a 2010 balance-sheet quote said
# "euros" verbatim while the value was written straight into MAD, ~5.1B MAD —
# an implausible balance-sheet size, off by the EUR/MAD rate). Every HPS report
# is otherwise denominated in MAD/DH, so any other currency mention is a red flag.
_CURRENCY_TRAP = re.compile(r"\beuros?\b|\bEUR\b|€|\bUSD\b|\bdollars?\b|\$")


class Command(BaseCommand):
    help = ("Targeted re-extraction for ONE metric across all annual reports "
            "currently missing a reliable value for it.")

    def add_arguments(self, parser):
        parser.add_argument("--metric", required=True, choices=list(METRIC_SPEC))
        parser.add_argument("--language", default="fr", choices=["fr", "en", "all"])
        parser.add_argument("--dry-run", action="store_true",
                            help="Extract and print, but don't write to the DB.")

    def handle(self, *args, **options):
        metric = options["metric"]
        query, description = METRIC_SPEC[metric]
        retriever = HybridRetriever()

        docs = Document.objects.filter(document_type="annual_report").order_by("year")
        if options["language"] != "all":
            docs = docs.filter(language=options["language"])

        targets = [
            d for d in docs
            if not FinancialMetric.objects.filter(
                document=d, metric_name=metric, reliable=True,
                extraction_method__in=[FinancialMetric.Method.LLM, FinancialMetric.Method.COMPUTED],
            ).exists()
        ]
        self.stdout.write(f"{len(targets)} rapport(s) sans '{metric}' fiable à traiter.\n")

        written = 0
        for doc in targets:
            chunks = retriever.search(query=f"{query} {doc.year}", top_k=8,
                                      years=[doc.year], document_ids=[doc.id],
                                      section_types=_FINANCIAL_SECTIONS)
            if not chunks:
                chunks = retriever.search(query=f"{query} {doc.year}", top_k=8,
                                          years=[doc.year], document_ids=[doc.id])
            if not chunks:
                self.stdout.write(f"  {doc.year} ({doc.language}) : aucun passage trouvé")
                continue

            context = "\n---\n".join(
                f"[p.{c['page_number']}] {c['content_text'][:1200]}" for c in chunks
            )
            extracted = _extract_figure(description, doc.year, context)
            if extracted is None:
                self.stdout.write(f"  {doc.year} ({doc.language}) : pas de valeur certaine")
                continue

            quote_lower = (extracted.get("quote") or "").lower()
            trap = next((p for p in _REJECT_PATTERNS[metric] if re.search(p, quote_lower)), None)
            if not trap and _CURRENCY_TRAP.search(quote_lower):
                trap = "devise non-MAD dans la citation"
            required = _REQUIRE_LABEL.get(metric)
            if not trap and required and not any(re.search(p, quote_lower) for p in required):
                trap = "citation sans libellé explicite du concept"
            # retained_earnings is logically a COMPONENT of equity, so it can
            # never exceed it. Found live: a garbled 2007 quote (word order
            # scrambled by table extraction) produced 3.23B MAD against an
            # equity of ~117M that same year — a plausibility band alone
            # wouldn't catch it (3.23B still looks like a "real" MAD amount),
            # but this cross-metric relationship makes the impossibility exact.
            if not trap and metric == "retained_earnings":
                equity_row = (FinancialMetric.objects
                              .filter(document=doc, metric_name="equity", reliable=True)
                              .first())
                if equity_row and extracted["value"] > float(equity_row.value):
                    trap = f"dépasse les capitaux propres ({float(equity_row.value):,.0f})"
            if trap:
                self.stdout.write(self.style.WARNING(
                    f"  {doc.year} ({doc.language}) : REJETÉ (piège '{trap}' dans la citation) "
                    f"-> {extracted['value']:,.0f}"
                ))
                continue

            # Fall back to the source chunk's own page when the LLM's JSON omits
            # "page" — same pattern as financial_series_tool. Without this, a
            # correctly-extracted, citation-confirmed value still gets rejected
            # downstream by clean_kpis as "preuve incomplète (page manquante)",
            # which is what happened to a chunk of the ORIGINAL bulk extraction.
            # The model occasionally ignores the "integer" instruction and
            # returns "p.30" instead of 30 — coerce or fall back rather than
            # write a non-numeric string into an IntegerField.
            page = extracted.get("page")
            if isinstance(page, str):
                digits = re.sub(r"\D", "", page)
                page = int(digits) if digits else None
            # Some model responses use -1 to mean "unknown".  It is not a
            # verifiable PDF page, so fall back to the retrieved chunk page.
            page = page if isinstance(page, int) and page > 0 else chunks[0]["page_number"]

            self.stdout.write(self.style.SUCCESS(
                f"  {doc.year} ({doc.language}) : {extracted['value']:,.0f} MAD "
                f"(p.{page}) — {extracted['quote'][:100]}"
            ))
            if not options["dry_run"]:
                FinancialMetric.objects.update_or_create(
                    document=doc, metric_name=metric, year=doc.year,
                    defaults={
                        "value": extracted["value"],
                        "unit": "MAD",
                        "scope": FinancialMetric.Scope.CONSOLIDATED,
                        "extraction_method": FinancialMetric.Method.LLM,
                        "page_reference": page,
                        "source_text": extracted.get("quote", ""),
                        "reliable": True,
                        "quality_note": "",
                    },
                )
                written += 1

        self.stdout.write(self.style.SUCCESS(
            f"\n{written} valeur(s) '{metric}' écrite(s)"
            + (" (dry-run, rien écrit)" if options["dry_run"] else "")
        ))
