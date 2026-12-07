output "cloud_run_service_url" {
  description = "HTTPS URL of the deployed SafeBite Cloud Run v2 service."
  value       = google_cloud_run_v2_service.safebite.uri
}

output "runtime_service_account_email" {
  description = "Least-privilege service account email attached to Cloud Run."
  value       = google_service_account.safebite_runtime.email
}

output "google_api_key_secret_name" {
  description = "Secret Manager resource name for the Gemini API key container."
  value       = google_secret_manager_secret.google_api_key.name
}

output "allergy_profile_secret_name" {
  description = "Secret Manager resource name for an optional private allergy profile JSON."
  value       = google_secret_manager_secret.allergy_profile.name
}

output "firestore_database_name" {
  description = "Provisioned Firestore Native database name."
  value       = google_firestore_database.default.name
}
