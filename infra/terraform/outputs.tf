output "cloud_run_service_uri" {
  description = "HTTPS endpoint URL of the deployed Agentic AI Teacher Cloud Run service."
  value       = google_cloud_run_v2_service.agentic_ai_teacher.uri
}

output "runtime_service_account_email" {
  description = "Email of the least-privilege Cloud Run runtime Service Account."
  value       = google_service_account.tutor_runtime.email
}

output "database_secret_name" {
  description = "Resource name of the Secret Manager secret for DATABASE_URL."
  value       = google_secret_manager_secret.database_url.name
}
