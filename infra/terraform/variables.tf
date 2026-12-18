variable "project_id" {
  description = "Google Cloud project ID where Agentic AI Teacher will be deployed."
  type        = string
  default     = "your-gcp-project-id"
}

variable "region" {
  description = "Google Cloud region for Cloud Run service deployment."
  type        = string
  default     = "us-central1"
}

variable "vertex_location" {
  description = "Vertex AI endpoint location for Gemini models (e.g. 'global')."
  type        = string
  default     = "global"
}

variable "service_name" {
  description = "Name of the Cloud Run service."
  type        = string
  default     = "agentic-ai-teacher"
}

variable "container_image" {
  description = "Artifact Registry container image URI to deploy."
  type        = string
  default     = "us-central1-docker.pkg.dev/your-gcp-project-id/agentic-ai-teacher/web:latest"
}

variable "fast_model" {
  description = "Gemini model for low-latency routing and clarity checks."
  type        = string
  default     = "gemini-3.8-flash"
}

variable "reasoning_model" {
  description = "Gemini model for analogy grounding and diagram synthesis."
  type        = string
  default     = "gemini-4-neon"
}

variable "database_secret_id" {
  description = "Secret Manager secret ID holding the production DATABASE_URL."
  type        = string
  default     = "agentic-ai-teacher-database-url"
}

variable "mount_database_secret_env" {
  description = "Set true after adding an external secret version to inject DATABASE_URL from Secret Manager."
  type        = bool
  default     = false
}

variable "cloud_sql_instance_connection_name" {
  description = "Optional Cloud SQL Postgres connection name (project:region:instance) for persistent sessions."
  type        = string
  default     = ""
}

variable "agent_engine_id" {
  description = "Optional Vertex AI Agent Engine ID for managed sessions and Memory Bank."
  type        = string
  default     = ""
}

variable "enable_apis" {
  description = "Whether Terraform should enable required Google Cloud APIs."
  type        = bool
  default     = true
}

variable "allow_public_access" {
  description = "Grant roles/run.invoker to allUsers (set false for IAM-authenticated deployments)."
  type        = bool
  default     = false
}
