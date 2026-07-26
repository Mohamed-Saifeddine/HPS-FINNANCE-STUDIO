from django.db import models


class Document(models.Model):
    class DocumentType(models.TextChoices):
        ANNUAL_REPORT = "annual_report", "Annual report"
        ESG_REPORT = "esg_report", "ESG report"
        INTERIM_REPORT = "interim_report", "Interim report"
        QUARTERLY_RELEASE = "quarterly_release", "Quarterly release"
        EARNINGS_PRESENTATION = "earnings_presentation", "Earnings presentation"
        PROXY_FORM = "proxy_form", "Proxy form"

    class Language(models.TextChoices):
        FRENCH = "fr", "French"
        ENGLISH = "en", "English"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        INGESTED = "ingested", "Ingested"
        FAILED = "failed", "Failed"

    year = models.IntegerField()
    title = models.CharField(max_length=255)
    document_type = models.CharField(max_length=32, choices=DocumentType.choices)
    language = models.CharField(max_length=2, choices=Language.choices)
    source_url = models.URLField()
    file_path = models.CharField(max_length=512)
    sha256 = models.CharField(max_length=64, unique=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    ingested_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-year"]

    def __str__(self):
        return f"{self.year} - {self.title}"


class FinancialMetric(models.Model):
    class MetricName(models.TextChoices):
        REVENUE = "revenue", "Revenue"
        NET_INCOME = "net_income", "Net income"
        EBITDA = "ebitda", "EBITDA"
        EBIT = "ebit", "EBIT"
        DEPRECIATION_AMORTIZATION = "depreciation_amortization", "Depreciation & amortization"
        ASSETS = "assets", "Assets"
        LIABILITIES = "liabilities", "Liabilities"
        EQUITY = "equity", "Equity"
        CASH_FLOW = "cash_flow", "Cash flow"
        ROE = "roe", "ROE"
        ROA = "roa", "ROA"
        OPERATING_MARGIN = "operating_margin", "Operating margin"
        NET_MARGIN = "net_margin", "Net margin"
        EBITDA_MARGIN = "ebitda_margin", "EBITDA margin"
        CASH = "cash", "Cash and cash equivalents"
        CURRENT_ASSETS = "current_assets", "Current assets"
        CURRENT_LIABILITIES = "current_liabilities", "Current liabilities"
        RETAINED_EARNINGS = "retained_earnings", "Retained earnings / reserves"
        WORKING_CAPITAL = "working_capital", "Working capital"
        NET_DEBT = "net_debt", "Net financial debt"
        EV = "ev", "Enterprise value"
        EV_EBITDA = "ev_ebitda", "EV / EBITDA"
        ALTMAN_Z = "altman_z", "Altman Z-score"

    class Scope(models.TextChoices):
        CONSOLIDATED = "consolidated", "Consolidated"
        PARENT = "parent", "Parent company"
        UNKNOWN = "unknown", "Unknown"

    class Method(models.TextChoices):
        REGEX = "regex", "Heuristic regex (v1)"
        LLM = "llm", "LLM structured extraction (v2)"
        COMPUTED = "computed", "Deterministic ratio (code, no LLM)"

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="financial_metrics")
    year = models.IntegerField()
    metric_name = models.CharField(max_length=32, choices=MetricName.choices)
    value = models.DecimalField(max_digits=20, decimal_places=4)
    unit = models.CharField(max_length=16)
    scope = models.CharField(max_length=16, choices=Scope.choices, default=Scope.UNKNOWN)
    extraction_method = models.CharField(max_length=8, choices=Method.choices, default=Method.REGEX)
    # Data-quality flag: rows the cleaning pass judged untrustworthy (bad extraction,
    # Total-Passif confusion, temporal outlier) are set False rather than deleted, so
    # nothing is lost and the decision stays reversible. Benchmark/tools use only True.
    reliable = models.BooleanField(default=True)
    quality_note = models.CharField(max_length=128, blank=True)
    page_reference = models.IntegerField(null=True, blank=True)
    section = models.CharField(max_length=255, blank=True)
    source_text = models.TextField(blank=True)

    class Meta:
        ordering = ["-year", "metric_name"]
        constraints = [
            models.UniqueConstraint(
                fields=["document", "metric_name", "year"],
                name="unique_metric_per_document_year",
            )
        ]

    def __str__(self):
        return f"{self.metric_name} {self.year} = {self.value} {self.unit}"


class QABenchmark(models.Model):
    """A ground-truth question/answer pair used to evaluate the system.

    Quantitative items are auto-generated from validated FinancialMetric rows
    (question + known value + known source); qualitative items are hand-authored.
    Serves as the objective yardstick required by the subject (accuracy,
    faithfulness, retrieval precision).
    """
    class Category(models.TextChoices):
        QUANTITATIVE = "quantitative", "Quantitative"
        QUALITATIVE = "qualitative", "Qualitative"

    question = models.TextField()
    expected_answer = models.TextField()
    expected_value = models.DecimalField(max_digits=20, decimal_places=4, null=True, blank=True)
    category = models.CharField(max_length=16, choices=Category.choices)
    source_document = models.ForeignKey(
        Document, on_delete=models.SET_NULL, null=True, blank=True, related_name="benchmark_items"
    )
    source_year = models.IntegerField(null=True, blank=True)
    metric_name = models.CharField(max_length=32, blank=True)

    class Meta:
        ordering = ["category", "source_year"]

    def __str__(self):
        return f"[{self.category}] {self.question[:60]}"


class ScrapingLog(models.Model):
    run_date = models.DateTimeField(auto_now_add=True)
    new_documents_found = models.IntegerField()
    status = models.CharField(max_length=255)

    class Meta:
        ordering = ["-run_date"]

    def __str__(self):
        return f"Run {self.run_date:%Y-%m-%d %H:%M} - {self.status}"


class MarketData(models.Model):
    """A timestamped market snapshot (price, market cap, beta...), scraped
    from stockanalysis.com — see documents/services/market_data.py.

    Every scrape inserts a new row rather than updating one: the price moves
    intraday, and keeping the history lets a stale snapshot be told apart
    from a fresh one (see `market_data_tool` in tools.py). Chosen over
    Investing.com after Investing.com's Cloudflare Bot Management returned a
    403 to both a plain request and a real headless-browser Playwright
    request (verified live, not assumed).
    """
    price = models.DecimalField(max_digits=14, decimal_places=2)
    currency = models.CharField(max_length=8, default="MAD")
    market_cap = models.DecimalField(max_digits=20, decimal_places=2, null=True, blank=True)
    shares_outstanding = models.DecimalField(max_digits=16, decimal_places=0, null=True, blank=True)
    pe_ratio = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    eps = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    beta = models.DecimalField(max_digits=8, decimal_places=4, null=True, blank=True)
    dividend_yield_pct = models.DecimalField(max_digits=6, decimal_places=2, null=True, blank=True)
    week52_low = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True)
    week52_high = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True)
    source_url = models.URLField()
    scraped_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-scraped_at"]

    def __str__(self):
        return f"[{self.scraped_at:%Y-%m-%d %H:%M}] {self.price} {self.currency}"


class Conversation(models.Model):
    """A chat thread — groups the AgentInteractions asked back-to-back in the
    same browser session, so the frontend can list and reopen past
    conversations the way ChatGPT does. Title defaults to the first question.
    """
    title = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self):
        return self.title or f"Conversation #{self.id}"


class AgentInteraction(models.Model):
    """One user question and the agent's overall handling of it.

    Stores the decomposed plan and the final answer so an interaction can be
    replayed and audited end to end (the subject requires auditable answers).
    """
    conversation = models.ForeignKey(
        Conversation, on_delete=models.CASCADE, related_name="interactions",
        null=True, blank=True,  # null: rows logged before this field existed
    )
    question = models.TextField()
    plan = models.JSONField(null=True, blank=True)
    final_answer = models.TextField(blank=True)
    # Denormalized rather than reconstructed from ToolCall: the frontend's
    # evidence panel needs the exact {document_id, page, quote, ...} shape
    # views.py::_extract_sources already computes once per request.
    sources = models.JSONField(null=True, blank=True)
    elapsed_seconds = models.FloatField(null=True, blank=True)
    model_name = models.CharField(max_length=64, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"[{self.created_at:%Y-%m-%d %H:%M}] {self.question[:60]}"


class ToolCall(models.Model):
    """A single tool invocation performed by the agent within an interaction.

    Captures which tool ran, its input/output and the sources it cited, in
    execution order — this is the fine-grained audit trail behind an answer.
    """
    interaction = models.ForeignKey(
        AgentInteraction, on_delete=models.CASCADE, related_name="tool_calls"
    )
    tool_name = models.CharField(max_length=64)
    tool_input = models.JSONField(null=True, blank=True)
    tool_output = models.JSONField(null=True, blank=True)
    sources_cited = models.JSONField(null=True, blank=True)
    step_order = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["interaction", "step_order"]

    def __str__(self):
        return f"{self.tool_name} (step {self.step_order})"
