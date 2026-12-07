locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "dlp.googleapis.com",
    "firestore.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
  ])

  runtime_project_roles = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/datastore.user",
    "roles/dlp.user",
    "roles/logging.logWriter",
  ])
}

# ------------------------------------------------------------------------------
# 1. Enable required Google Cloud APIs
# ------------------------------------------------------------------------------

resource "google_project_service" "required" {
  for_each = local.required_apis

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# ------------------------------------------------------------------------------
# 2. Least-privilege runtime service account
# ------------------------------------------------------------------------------

resource "google_service_account" "safebite_runtime" {
  project      = var.project_id
  account_id   = "${substr(var.service_name, 0, 22)}-sa"
  display_name = "SafeBite OAS Concierge Runtime Service Account"
  description  = "Least-privilege identity for SafeBite Cloud Run, Firestore, Secret Manager, and Cloud Trace."
}

resource "google_project_iam_member" "runtime_roles" {
  for_each = local.runtime_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.safebite_runtime.email}"

  depends_on = [google_project_service.required]
}

# ------------------------------------------------------------------------------
# 3. Secret Manager containers (populate secret versions out-of-band; never in TF)
# ------------------------------------------------------------------------------

resource "google_secret_manager_secret" "google_api_key" {
  project   = var.project_id
  secret_id = var.google_api_key_secret_id

  replication {
    auto {}
  }

  labels = {
    app        = "safebite"
    managed_by = "terraform"
  }

  depends_on = [google_project_service.required]
}

resource "google_secret_manager_secret" "allergy_profile" {
  project   = var.project_id
  secret_id = var.allergy_profile_secret_id

  replication {
    auto {}
  }

  labels = {
    app        = "safebite"
    managed_by = "terraform"
    data_class = "sensitive"
  }

  depends_on = [google_project_service.required]
}

resource "google_secret_manager_secret_iam_member" "api_key_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.google_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.safebite_runtime.email}"
}

resource "google_secret_manager_secret_iam_member" "profile_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.allergy_profile.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.safebite_runtime.email}"
}

# ------------------------------------------------------------------------------
# 4. Firestore (Native Mode) for persistent sessions, pantry & preferences
# ------------------------------------------------------------------------------

resource "google_firestore_database" "default" {
  project                     = var.project_id
  name                        = "(default)"
  location_id                 = var.firestore_location
  type                        = "FIRESTORE_NATIVE"
  concurrency_mode            = "OPTIMISTIC"
  app_engine_integration_mode = "DISABLED"
  deletion_policy             = "ABANDON"

  depends_on = [google_project_service.required]
}

# ------------------------------------------------------------------------------
# 5. Cloud Run v2 service
# ------------------------------------------------------------------------------

resource "google_cloud_run_v2_service" "safebite" {
  project  = var.project_id
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.safebite_runtime.email

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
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

      env {
        name  = "APP_ENV"
        value = "production"
      }

      env {
        name  = "LOG_LEVEL"
        value = "INFO"
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "FAST_MODEL"
        value = var.fast_model
      }

      env {
        name  = "PLANNER_MODEL"
        value = var.planner_model
      }

      env {
        name  = "STORAGE_BACKEND"
        value = "firestore"
      }

      env {
        name  = "FIRESTORE_DATABASE"
        value = google_firestore_database.default.name
      }

      env {
        name  = "USE_SECRET_MANAGER"
        value = "true"
      }

      env {
        name  = "SECRET_MANAGER_FALLBACK_TO_ENV"
        value = "false"
      }

      env {
        name  = "GOOGLE_API_KEY_SECRET_ID"
        value = google_secret_manager_secret.google_api_key.secret_id
      }

      env {
        name  = "ALLERGY_PROFILE_SECRET_ID"
        value = google_secret_manager_secret.allergy_profile.secret_id
      }

      env {
        name  = "WEEKLY_BUDGET_CAP_USD"
        value = tostring(var.weekly_budget_cap_usd)
      }

      env {
        name  = "ENABLE_CLOUD_TRACE"
        value = tostring(var.enable_cloud_trace)
      }

      env {
        name  = "ENABLE_CLOUD_DLP"
        value = tostring(var.enable_cloud_dlp)
      }

      env {
        name = "GOOGLE_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.google_api_key.secret_id
            version = "latest"
          }
        }
      }
    }
  }

  depends_on = [
    google_project_service.required,
    google_secret_manager_secret_iam_member.api_key_accessor,
    google_secret_manager_secret_iam_member.profile_accessor,
    google_firestore_database.default,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  count = var.allow_unauthenticated ? 1 : 0

  project  = var.project_id
  location = google_cloud_run_v2_service.safebite.location
  name     = google_cloud_run_v2_service.safebite.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
