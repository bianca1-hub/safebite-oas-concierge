variable "project_id" {
  description = "Target Google Cloud project ID (supply via terraform.tfvars or TF_VAR_project_id; never hardcode)."
  type        = string

  validation {
    condition     = length(trimspace(var.project_id)) > 0 && var.project_id != "your-gcp-project-id"
    error_message = "Set project_id to your real GCP project ID in terraform.tfvars (gitignored) or TF_VAR_project_id."
  }
}

variable "region" {
  description = "Primary Google Cloud region for Cloud Run and Secret Manager workloads."
  type        = string
  default     = "us-central1"
}

variable "firestore_location" {
  description = "Firestore Native database location (multi-region e.g. 'nam5' or regional e.g. 'us-central1')."
  type        = string
  default     = "nam5"
}

variable "service_name" {
  description = "Cloud Run v2 service name and resource prefix."
  type        = string
  default     = "safebite-oas-concierge"
}

variable "container_image" {
  description = "Container image URI built from the repository Dockerfile (e.g. Artifact Registry URI)."
  type        = string
}

variable "fast_model" {
  description = "Gemini Flash model ID used for routing, parallel research, and safety verification."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "planner_model" {
  description = "Gemini Pro model ID used for multi-constraint weekly meal planning."
  type        = string
  default     = "gemini-2.5-pro"
}

variable "weekly_budget_cap_usd" {
  description = "Default hard weekly grocery spending cap in USD."
  type        = number
  default     = 120.0
}

variable "google_api_key_secret_id" {
  description = "Secret Manager secret ID storing the Gemini API key (populate version out-of-band)."
  type        = string
  default     = "safebite-google-api-key"
}

variable "allergy_profile_secret_id" {
  description = "Optional Secret Manager secret ID storing a private personal allergy profile JSON."
  type        = string
  default     = "safebite-allergy-profile"
}

variable "enable_cloud_trace" {
  description = "Enable OpenTelemetry Cloud Trace span export from Cloud Run."
  type        = bool
  default     = true
}

variable "enable_cloud_dlp" {
  description = "Enable Google Cloud DLP inspection in PIIRedactionMiddleware (falls back to regex when false)."
  type        = bool
  default     = false
}

variable "min_instances" {
  description = "Minimum Cloud Run container instances."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum Cloud Run container instances."
  type        = number
  default     = 2
}

variable "allow_unauthenticated" {
  description = "Whether to allow unauthenticated invocations on Cloud Run (false recommended)."
  type        = bool
  default     = false
}
