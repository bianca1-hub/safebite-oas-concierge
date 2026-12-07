"""Local pantry inventory inspection tool (`check_pantry_inventory`)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from opentelemetry import trace
from pydantic import ValidationError

from safebite.observability.tracing import instrument_tool_call
from safebite.tools.schemas import (
    PantryInventoryFixture,
    PantryInventoryInput,
    PantryInventoryOutput,
    PantryItem,
    RecoveryInstruction,
    ToolStatus,
)


def check_pantry_inventory(
    pantry_path: str | Path = "data/pantry/sample_pantry.json",
    category: str | None = None,
    include_expired: bool = False,
    reference_date: str | date | None = None,
    *,
    base_dir: Path | None = None,
    logger: logging.Logger | None = None,
    tracer: trace.Tracer | None = None,
) -> PantryInventoryOutput:
    """Inspect local pantry inventory to prioritize on-hand ingredients and flag restocks.

    Validates the pantry JSON fixture against ``PantryInventoryFixture``,
    partitions items into ``available_items``, ``low_stock_items``, and
    ``expired_items`` relative to ``reference_date``, and surfaces catalog SKUs
    recommended for restocking.

    Args:
        pantry_path: Path to the pantry JSON file (defaults to synthetic sample).
        category: Optional case-insensitive category filter (e.g., ``"grains"``).
        include_expired: If ``True``, return expired items in ``expired_items``;
            expired items are never placed in ``available_items``.
        reference_date: ISO ``YYYY-MM-DD`` string or ``date`` for expiry checks
            (defaults to current UTC date).
        base_dir: Optional base directory used to resolve relative paths.
        logger: Optional structured logger override.
        tracer: Optional OpenTelemetry tracer override.

    Returns:
        ``PantryInventoryOutput`` containing categorized pantry items and
        ``restock_suggested_skus``.

    Failure Recovery:
        - ``PANTRY_NOT_FOUND``: Proceed assuming an empty pantry and build the
          full weekly grocery list from the catalog.
        - ``PANTRY_SCHEMA_INVALID``: Do not trust corrupted inventory data; ask
          the user to confirm key on-hand staples.
        - ``NO_MATCHING_PANTRY_ITEMS``: Retry without a ``category`` filter or
          search the grocery catalog for needed items.
    """
    today_utc = datetime.now(tz=UTC).date()
    raw_args: dict[str, Any] = {
        "pantry_path": str(pantry_path),
        "category": category,
        "include_expired": include_expired,
        "reference_date": str(reference_date) if reference_date is not None else None,
    }
    with instrument_tool_call(
        "check_pantry_inventory",
        intent="Inspect available, low-stock, and expired pantry items before meal planning",
        arguments=raw_args,
        logger=logger,
        tracer=tracer,
    ) as outcome:
        try:
            validated = PantryInventoryInput.model_validate(
                {
                    "pantry_path": str(pantry_path),
                    "category": category,
                    "include_expired": include_expired,
                    "reference_date": reference_date,
                }
            )
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else "Invalid pantry arguments"
            output = PantryInventoryOutput(
                status=ToolStatus.ERROR,
                reference_date=today_utc,
                recovery=RecoveryInstruction(
                    error_code="INVALID_INPUT",
                    summary=f"Invalid pantry lookup input: {first_msg}",
                    recommended_next_tool="check_pantry_inventory",
                    actionable_steps=[
                        "Provide reference_date in ISO YYYY-MM-DD format if specified.",
                        "Provide a non-empty pantry_path.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="INVALID_INPUT")
            return output

        effective_date = validated.reference_date or today_utc
        target = Path(validated.pantry_path)
        if not target.is_absolute() and base_dir is not None:
            target = base_dir / target

        if not target.is_file():
            output = PantryInventoryOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                reference_date=effective_date,
                recovery=RecoveryInstruction(
                    error_code="PANTRY_NOT_FOUND",
                    summary=f"Pantry inventory file was not found at '{validated.pantry_path}'.",
                    recommended_next_tool="search_safe_grocery_substitutes",
                    actionable_steps=[
                        "Treat the pantry as empty for this planning session.",
                        "Ask the user which staples they already have at home, or plan a "
                        "complete grocery cart from the catalog.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="PANTRY_NOT_FOUND")
            return output

        try:
            raw_data = json.loads(target.read_text(encoding="utf-8"))
            fixture = PantryInventoryFixture.model_validate(raw_data)
        except (json.JSONDecodeError, ValidationError, OSError) as exc:
            output = PantryInventoryOutput(
                status=ToolStatus.RECOVERY_REQUIRED,
                reference_date=effective_date,
                recovery=RecoveryInstruction(
                    error_code="PANTRY_SCHEMA_INVALID",
                    summary=f"Pantry inventory file failed validation: {type(exc).__name__}",
                    actionable_steps=[
                        "Do not rely on malformed pantry data.",
                        "Repair the pantry JSON file to match PantryInventoryFixture schema "
                        "or ask the user to list available ingredients.",
                    ],
                ),
            )
            outcome.record(status=output.status.value, error_code="PANTRY_SCHEMA_INVALID")
            return output

        filtered = fixture.items
        if validated.category:
            wanted = validated.category.strip().lower()
            filtered = [item for item in fixture.items if item.category.lower() == wanted]
            if not filtered:
                output = PantryInventoryOutput(
                    status=ToolStatus.RECOVERY_REQUIRED,
                    pantry_id=fixture.pantry_id,
                    reference_date=effective_date,
                    recovery=RecoveryInstruction(
                        error_code="NO_MATCHING_PANTRY_ITEMS",
                        summary=f"No pantry items matched category '{validated.category}'.",
                        recommended_next_tool="check_pantry_inventory",
                        actionable_steps=[
                            "Re-call check_pantry_inventory with category=None to list all items.",
                            "Search the grocery catalog if this category needs to be purchased.",
                        ],
                    ),
                )
                outcome.record(status=output.status.value, error_code="NO_MATCHING_PANTRY_ITEMS")
                return output

        available: list[PantryItem] = []
        low_stock: list[PantryItem] = []
        expired: list[PantryItem] = []
        restock_skus: list[str] = []

        for item in filtered:
            if item.expires_on < effective_date:
                if validated.include_expired:
                    expired.append(item)
                if item.catalog_sku and item.catalog_sku not in restock_skus:
                    restock_skus.append(item.catalog_sku)
                continue

            if item.quantity <= 0:
                if item.catalog_sku and item.catalog_sku not in restock_skus:
                    restock_skus.append(item.catalog_sku)
                continue

            available.append(item)
            if item.quantity <= item.low_stock_threshold:
                low_stock.append(item)
                if item.catalog_sku and item.catalog_sku not in restock_skus:
                    restock_skus.append(item.catalog_sku)

        output = PantryInventoryOutput(
            status=ToolStatus.OK,
            pantry_id=fixture.pantry_id,
            reference_date=effective_date,
            available_items=available,
            low_stock_items=low_stock,
            expired_items=expired,
            restock_suggested_skus=restock_skus,
        )
        outcome.record(
            status=output.status.value,
            summary={
                "available_count": len(available),
                "low_stock_count": len(low_stock),
                "expired_returned_count": len(expired),
                "restock_sku_count": len(restock_skus),
            },
        )
        return output
