# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
#
"""Loader for file-based data sources (CSV, Excel, Parquet, etc.).

Supports reading and streaming via chunking.
"""

import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import pandas as pd

from ._base import DataLoader


class FileLoader(DataLoader):
    """Loader for file-based data sources (CSV, Excel, Parquet, etc.).
    
    Supports reading and streaming via chunking.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize the FileLoader.
        
        Args:
            config: Configuration dictionary for the FileLoader:
            
                - file_path: Path to the data file.
                - file_type: 'csv', 'excel', 'parquet', etc. (optional, inferred from extension)
                - time_column: Name of the time column (default 'time').
                - chunk_size: Number of rows per chunk for streaming (default 1).
                - pandas_args: Additional arguments for pandas read functions.
        """
        super().__init__(config)
        self.file_path = Path(self.config.get("file_path", ""))
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")
            
        self.time_column = self.config.get("time_column", "time")
        self.chunk_size = self.config.get("chunk_size", 1)
        self.pandas_args = self.config.get("pandas_args", {})
        
        self._file_type = self.config.get("file_type", self.file_path.suffix.lstrip(".").lower())
        self._iterator = None
        self._data_cache = None # For caching full data if needed

    def connect(self) -> None:
        """
        For files, 'connect' prepares the file for reading (e.g. checks existence).
        For streaming, it might initialize the iterator.
        """
        if not self.file_path.exists():
             raise FileNotFoundError(f"File not found: {self.file_path}")
        self._is_connected = True
        self.logger.info(f"Connected to file: {self.file_path}")

    def close(self) -> None:
        self._iterator = None
        self._data_cache = None
        self._is_connected = False
        self.logger.info(f"Closed file: {self.file_path}")

    def read(
        self,
        n_samples: int = -1,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        start_index: Optional[int] = None,
        end_index: Optional[int] = None
    ) -> pd.DataFrame:
        """Read data from file.
        
        Args:
            n_samples: Number of samples to read. -1 means read all available.
            start_time: Start timestamp for filtering (inclusive).
            end_time: End timestamp for filtering (inclusive).
            start_index: Start index for slicing (inclusive).
            end_index: End index for slicing (exclusive).
            
        Returns:
            DataFrame containing the read data.
        """
        if not self._is_connected:
            self.connect()

        # Use cache if available and covers the request (naive check: if cached, use it)
        if self._data_cache is not None:
            df = self._data_cache
            
            # Slice by index
            start = start_index if start_index is not None else 0
            end = end_index if end_index is not None else len(df)
            if n_samples > 0:
                end = min(end, start + n_samples)
            
            df_slice = df.iloc[start:end]
            
            # Filter by time
            if start_time is not None or end_time is not None:
                if self.time_column in df_slice.columns:
                    if start_time is not None:
                        df_slice = df_slice[df_slice[self.time_column] >= start_time]
                    if end_time is not None:
                        df_slice = df_slice[df_slice[self.time_column] <= end_time]
            
            return df_slice

        # Prepare arguments for reading
        args = self.pandas_args.copy()
        
        # Logic for Partial Read (CSV only efficiently)
        # For others, we might have to read full then slice
        
        if self._file_type == 'csv':
            # Handle Index Slicing
            offset = 0
            if start_index is not None and start_index > 0:
                # To skip N rows but keep header (assumed at row 0), 
                # we need valid logic. Simplest: skiprows=range(1, N+1)
                # This assumes header is on line 0.
                args['skiprows'] = range(1, start_index + 1)
                offset = start_index
            
            limit = None
            if end_index is not None:
                limit = end_index - offset
            
            if n_samples > 0:
                if limit is not None:
                    limit = min(limit, n_samples)
                else:
                    limit = n_samples
            
            if limit is not None:
                args['nrows'] = limit
                
            df = pd.read_csv(self.file_path, **args)
            
        else:
            # Fallback for non-CSV: read full then slice
            df = self._read_full_file()
            # Cache it since we read full
            self._data_cache = df
            
            start = start_index if start_index is not None else 0
            end = end_index if end_index is not None else len(df)
            if n_samples > 0:
                end = min(end, start + n_samples)
            df = df.iloc[start:end]

        # Filter by time
        if start_time is not None or end_time is not None:
            if self.time_column in df.columns:
                if start_time is not None:
                    df = df[df[self.time_column] >= start_time]
                if end_time is not None:
                    df = df[df[self.time_column] <= end_time]
        
        return df

    def stream(
        self,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        start_index: Optional[int] = None,
        end_index: Optional[int] = None
    ) -> Generator[Tuple[float, Dict[str, Any]], None, None]:
        """Stream data row by row (or chunk by chunk treated as single steps).
        
        Args:
            start_time: Start timestamp for filtering (inclusive).
            end_time: End timestamp for filtering (inclusive).
            start_index: Start index for slicing (inclusive).
            end_index: End index for slicing (exclusive).
            
        Yields:
            Tuple of (time, data_dict) for each row.
        """
        if not self._is_connected:
            self.connect()

        # Helper to check if row passes filters
        def _passes_filter(idx: int, time_val: float) -> bool:
            if start_index is not None and idx < start_index:
                return False
            if end_index is not None and idx >= end_index:
                return False
            if start_time is not None and time_val < start_time:
                return False
            if end_time is not None and time_val > end_time:
                return False
            return True

        row_idx = 0
        
        # For CSV, we can use chunksize
        if self._file_type == 'csv':
            args = self.pandas_args.copy()
            args['chunksize'] = self.chunk_size
            iterator = pd.read_csv(self.file_path, **args)
            
            for chunk in iterator:
                for _, row in chunk.iterrows():
                    data_dict = row.to_dict()
                    time_val = data_dict.get(self.time_column, 0.0)
                    
                    if _passes_filter(row_idx, time_val):
                        data_dict = self._map_data(data_dict)
                        yield time_val, data_dict
                    
                    row_idx += 1
                    
                    # Early exit if past end_index
                    if end_index is not None and row_idx >= end_index:
                        return
        else:
            # For others, read full and iterate
            if self._data_cache is None:
                self._data_cache = self._read_full_file()
            
            for _, row in self._data_cache.iterrows():
                data_dict = row.to_dict()
                time_val = data_dict.get(self.time_column, 0.0)
                
                if _passes_filter(row_idx, time_val):
                    data_dict = self._map_data(data_dict)
                    yield time_val, data_dict
                
                row_idx += 1
                
                # Early exit if past end_index
                if end_index is not None and row_idx >= end_index:
                    return

    
    def _read_full_file(self) -> pd.DataFrame:
        """Read the full file into a DataFrame.
        
        Returns:
            DataFrame containing the full data.
        """
        if self._file_type == 'csv':
            return pd.read_csv(self.file_path, **self.pandas_args)
        elif self._file_type in ['xls', 'xlsx', 'excel']:
            return pd.read_excel(self.file_path, **self.pandas_args)
        elif self._file_type == 'parquet':
            return pd.read_parquet(self.file_path, **self.pandas_args)
        else:
            raise ValueError(f"Unsupported file type: {self._file_type}")

    def reset(self):
        self._iterator = None
        # We don't clear cache on reset, to avoid re-reading

