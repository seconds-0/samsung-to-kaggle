#!/usr/bin/env python3
"""
Seconds Zero Count Utility

This module provides functionality to count occurrences of zero seconds
in time-based data, which is useful for Samsung to Kaggle data conversion.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Union, List, Dict, Any


class SecondsZeroCounter:
    """Counts occurrences of zero seconds in time-based data."""
    
    def __init__(self):
        self.count = 0
        self.total_records = 0
        
    def count_zero_seconds(self, data: Union[pd.DataFrame, List, np.ndarray]) -> Dict[str, Any]:
        """
        Count zero seconds in time-based data.
        
        Args:
            data: Input data containing time information
            
        Returns:
            Dictionary with count statistics
        """
        self.count = 0
        self.total_records = 0
        
        if isinstance(data, pd.DataFrame):
            return self._count_dataframe(data)
        elif isinstance(data, list):
            return self._count_list(data)
        elif isinstance(data, np.ndarray):
            return self._count_array(data)
        else:
            raise ValueError("Unsupported data type. Use DataFrame, list, or numpy array.")
    
    def _count_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Count zero seconds in DataFrame."""
        # Look for datetime columns
        datetime_cols = df.select_dtypes(include=['datetime64']).columns
        
        if len(datetime_cols) == 0:
            # Try to convert string columns to datetime
            for col in df.columns:
                if df[col].dtype == 'object':
                    try:
                        df[col] = pd.to_datetime(df[col])
                        datetime_cols = [col]
                        break
                    except:
                        continue
        
        if len(datetime_cols) == 0:
            return {"error": "No datetime columns found"}
        
        # Count zero seconds
        for col in datetime_cols:
            zero_seconds = df[col].dt.second == 0
            self.count += zero_seconds.sum()
            self.total_records += len(df)
        
        return {
            "zero_seconds_count": self.count,
            "total_records": self.total_records,
            "percentage": (self.count / self.total_records * 100) if self.total_records > 0 else 0,
            "datetime_columns": list(datetime_cols)
        }
    
    def _count_list(self, data: List) -> Dict[str, Any]:
        """Count zero seconds in list of datetime objects."""
        self.total_records = len(data)
        
        for item in data:
            if isinstance(item, datetime):
                if item.second == 0:
                    self.count += 1
            elif isinstance(item, str):
                try:
                    dt = pd.to_datetime(item)
                    if dt.second == 0:
                        self.count += 1
                except:
                    continue
        
        return {
            "zero_seconds_count": self.count,
            "total_records": self.total_records,
            "percentage": (self.count / self.total_records * 100) if self.total_records > 0 else 0
        }
    
    def _count_array(self, data: np.ndarray) -> Dict[str, Any]:
        """Count zero seconds in numpy array."""
        self.total_records = len(data)
        
        # Convert to datetime if possible
        try:
            if data.dtype.kind in ['U', 'S']:  # Unicode or byte string
                dt_array = pd.to_datetime(data)
            else:
                dt_array = pd.to_datetime(data)
            
            zero_seconds = dt_array.second == 0
            self.count = zero_seconds.sum()
        except:
            return {"error": "Could not convert array to datetime"}
        
        return {
            "zero_seconds_count": self.count,
            "total_records": self.total_records,
            "percentage": (self.count / self.total_records * 100) if self.total_records > 0 else 0
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        return {
            "zero_seconds_count": self.count,
            "total_records": self.total_records,
            "percentage": (self.count / self.total_records * 100) if self.total_records > 0 else 0
        }


def main():
    """Example usage of SecondsZeroCounter."""
    # Example data
    sample_data = [
        "2023-01-01 10:00:00",
        "2023-01-01 10:00:30",
        "2023-01-01 11:00:00",
        "2023-01-01 12:30:45",
        "2023-01-01 13:00:00"
    ]
    
    counter = SecondsZeroCounter()
    result = counter.count_zero_seconds(sample_data)
    
    print("Seconds Zero Count Results:")
    print(f"Zero seconds count: {result['zero_seconds_count']}")
    print(f"Total records: {result['total_records']}")
    print(f"Percentage: {result['percentage']:.2f}%")


if __name__ == "__main__":
    main()
