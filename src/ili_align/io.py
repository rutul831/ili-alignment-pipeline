"""
Input/Output utilities for reading ILI run data files.

Supports CSV and Excel formats with automatic detection.
"""

from pathlib import Path
from typing import Optional

import pandas as pd


def read_run(path: Path, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """
    Read an ILI run dataset from a file.
    
    Automatically detects file format (CSV or Excel) based on extension.
    
    Args:
        path: Path to the input file (CSV or Excel)
        sheet_name: Optional sheet name for Excel files. If None and file is Excel,
                   reads the first sheet (or second if first appears to be metadata)
    
    Returns:
        DataFrame containing the run data
    
    Raises:
        FileNotFoundError: If the file does not exist
        ValueError: If the file format is not supported
    
    Examples:
        >>> df = read_run(Path("run1.csv"))
        >>> df = read_run(Path("data.xlsx"), sheet_name="2022")
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    suffix = path.suffix.lower()
    
    if suffix == ".csv":
        return _read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        return _read_excel(path, sheet_name)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .csv, .xlsx, or .xls")


def _read_csv(path: Path) -> pd.DataFrame:
    """
    Read a CSV file with common encoding handling.
    
    Args:
        path: Path to the CSV file
    
    Returns:
        DataFrame containing the CSV data
    """
    # Try common encodings
    encodings = ["utf-8", "latin-1", "cp1252"]
    
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    
    # Last resort: read with errors='replace'
    return pd.read_csv(path, encoding="utf-8", errors="replace")


def _read_excel(path: Path, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """
    Read an Excel file.
    
    Args:
        path: Path to the Excel file
        sheet_name: Optional sheet name. If None, reads the first data sheet.
    
    Returns:
        DataFrame containing the Excel data
    """
    xls = pd.ExcelFile(path)
    
    if sheet_name is not None:
        if sheet_name not in xls.sheet_names:
            raise ValueError(
                f"Sheet '{sheet_name}' not found. Available: {xls.sheet_names}"
            )
        return xls.parse(sheet_name)
    
    # If no sheet specified, try to find the first data sheet
    # Skip sheets that look like metadata (small row count)
    for name in xls.sheet_names:
        df = xls.parse(name)
        if len(df) > 10:  # Assume real data has more than 10 rows
            return df
    
    # Fallback to first sheet
    return xls.parse(xls.sheet_names[0])


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """
    Write a DataFrame to CSV.
    
    Args:
        df: DataFrame to write
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


# TODO: Add support for reading from database sources
# TODO: Add support for parquet format for large datasets
