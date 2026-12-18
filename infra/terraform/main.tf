terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_services = toset([
    "aiplatform.googleapis.com",
    "cloudtrace.googleapis.com",
    "dlp.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "sqladmin.googleapis.com",
  ])

  runtime_iam_roles = toset([
    "roles/aiplatform.user",
    "roles/secretmanager.secretAccessor",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/dlp.user",
    "roles/cloudsql.client",
  ])
}

resource "google_project_service" "required" {
  for_each           = var.enable_apis ? local.required_services : toset([])
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# Least-privilege dedicated runtime Service Account
resource "google_service_account" "tutor_runtime" {
  account_id   = "${var.service_name}-sa"
  display_name = "Agentic AI Teacher Cloud Run Service Account"
  description  = "Least-privilege identity for Vertex AI, Secret Manager, Cloud Trace, Cloud Logging, DLP, and Cloud SQL."
}

resource "google_project_iam_member" "tutor_runtime_roles" {
  for_each = local.runtime_iam_roles
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.tutor_runtime.email}"
}

# Secret Manager container resource ONLY — secret payload versions are added out-of-band, never in .tf!
resource "google_secret_manager_secret" "database_url" {
  secret_id = var.database_secret_id

  replication {
    auto {}
  }

  labels = {
    app       = var.service_name
    component = "session-store"
  }

  depends_on = [google_project_service.required]
}

resource "google_cloud_run_v2_service" "agentic_ai_teacher" {
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.tutor_runtime.email

    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }

    dynamic "volumes" {
      for_each = var.cloud_sql_instance_connection_name != "" ? [var.cloud_sql_instance_connection_name] : []
      content {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [volumes.value]
        }
      }
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }

      dynamic "volume_mounts" {
        for_each = var.cloud_sql_instance_connection_name != "" ? [1] : []
        content {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "True"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.vertex_location
      }
      env {
        name  = "FAST_MODEL"
        value = var.fast_model
      }
      env {
        name  = "REASONING_MODEL"
        value = var.reasoning_model
      }
      env {
        name  = "AGENT_ENGINE_ID"
        value = var.agent_engine_id
      }
      env {
        name  = "USE_SECRET_MANAGER"
        value = "true"
      }
      env {
        name  = "CLOUD_TRACE_ENABLED"
        value = "true"
      }
      env {
        name  = "CLOUD_LOGGING_ENABLED"
        value = "true"
      }
      env {
        name  = "DLP_ENABLED"
        value = "true"
      }
      # Mirrors ADK `--trace_to_cloud` OpenTelemetry exporter activation in Cloud Run.
      env {
        name  = "ADK_TRACE_TO_CLOUD"
        value = "true"
      }

      dynamic "env" {
        for_each = var.mount_database_secret_env ? [1] : []
        content {
          name = "DATABASE_URL"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.database_url.secret_id
              version = "latest"
            }
          }
        }
      }

      startup_probe {
        http_get {
          path = "/health"
          port = 8080
        }
        initial_delay_seconds = 3
        period_seconds        = 5
        failure_threshold     = 12
      }

      liveness_probe {
        http_get {
          path = "/health"
          port = 8080
        }
        period_seconds = 30
      }
    }
  }

  depends_on = [
    google_project_service.required,
    google_project_iam_member.tutor_runtime_roles,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  count    = var.allow_public_access ? 1 : 0
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.agentic_ai_teacher.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
