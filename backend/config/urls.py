"""
URL configuration for config project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path

from documents import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/ask', views.ask_api),     # endpoint JSON consommé par le front React
    path('api/document-preview', views.document_preview),  # image PNG d'une page PDF
    path('api/document-file', views.document_file),  # PDF brut complet (ouverture native navigateur)
    path('api/documents', views.documents_api),  # liste des documents + statut vectorisation
    path('api/documents/upload', views.documents_upload),  # enregistrement d'un nouveau PDF
    path('api/chart-image/<str:filename>', views.chart_image),  # PNG généré par chart_tool
    path('api/reports/export-pdf', views.report_export_pdf),  # export PDF d'un brouillon de rapport validé
    path('api/reports/generate', views.report_generate_api),  # validation HITL puis génération du brouillon
    path('api/report-file', views.report_file),  # PDF financier généré
    path('api/conversations', views.conversations_api),  # liste des conversations passées
    path('api/conversations/<int:conversation_id>', views.conversation_detail_api),  # détail d'une conversation
    path('api/dashboard', views.dashboard_api),  # résumé KPI (base) + marché (bourse) pour l'Accueil
]
