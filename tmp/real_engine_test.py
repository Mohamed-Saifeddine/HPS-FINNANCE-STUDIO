import json
import time

from django.test import Client


QUESTIONS = [
    (
        "narrative",
        "Compare le discours du management sur la croissance, les risques et la stratégie entre les rapports 2022, 2023, 2024 et 2025. Identifie les thèmes apparus, maintenus ou abandonnés.",
    ),
    (
        "outlook",
        "Quelles perspectives de croissance annoncées par HPS dans le rapport 2022 ont-elles été réalisées en 2023 et 2024 ? Compare les objectifs annoncés aux résultats publiés.",
    ),
    (
        "claim",
        "Vérifie si l'affirmation du management selon laquelle HPS a amélioré sa rentabilité en 2024 est confirmée par le chiffre d'affaires, la marge opérationnelle et le résultat net.",
    ),
]


client = Client()
results = []
for name, question in QUESTIONS:
    started = time.perf_counter()
    response = client.post(
        "/api/ask",
        data=json.dumps({"question": question, "agent": "multi"}),
        content_type="application/json",
        HTTP_HOST="127.0.0.1",
    )
    elapsed = round(time.perf_counter() - started, 2)
    try:
        payload = response.json()
    except Exception:
        payload = {"raw": response.content.decode("utf-8", "replace")[:1000]}
    intelligence = payload.get("query_intelligence") or {}
    results.append(
        {
            "name": name,
            "http": response.status_code,
            "seconds": elapsed,
            "reported_seconds": payload.get("elapsed"),
            "intent": intelligence.get("intent"),
            "workflow": intelligence.get("recommended_workflow"),
            "tools": [
                item.get("name")
                for item in payload.get("tools", [])
                if isinstance(item, dict)
            ],
            "source_count": len(payload.get("sources", [])),
            "answer": (payload.get("answer") or "")[:1600],
            "error": payload.get("error"),
        }
    )

print(json.dumps(results, ensure_ascii=False, indent=2))
