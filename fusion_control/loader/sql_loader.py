# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
#
from typing import Any, Dict, Generator, Optional, Tuple, Union
import pandas as pd
from sqlalchemy import create_engine, text

from ._base import DataLoader

class SqlLoader(DataLoader):
    """Loader data from SQL database."""

    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Configuration dictionary for the SqlLoader:
            
                - connection_string: SQLAlchemy connection string.
                - query: SQL query to execute (should order by time if streaming).
                - table: Table name (alternative to query).
                - time_column: Name of the time column.
                - chunk_size: Number of rows to fetch per batch for streaming.
        """
        super().__init__(config)
        self.connection_string = self.config.get("connection_string")
        if not self.connection_string:
            raise ValueError("connection_string is required for SqlLoader")
            
        self.query = self.config.get("query")
        self.table = self.config.get("table")
        if not self.query and not self.table:
            raise ValueError("Either 'query' or 'table' must be provided")
            
        self.time_column = self.config.get("time_column", "time")
        self.chunk_size = self.config.get("chunk_size", 1000)
        
        self.engine = None
        self.connection = None

    def connect(self) -> None:
        if not self.engine:
            self.engine = create_engine(self.connection_string)
        
        if not self.connection or self.connection.closed:
            self.connection = self.engine.connect()
            self._is_connected = True
            self.logger.info("Connected to SQL database")

    def close(self) -> None:
        if self.connection:
            self.connection.close()
            self.connection = None
        self._is_connected = False
        self.logger.info("Closed SQL connection")

    def _get_query_text(self) -> str:
        if self.query:
            return self.query
        else:
            return f"SELECT * FROM {self.table}"

    def read(
        self,
        n_samples: int = -1,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        start_index: Optional[int] = None,
        end_index: Optional[int] = None
    ) -> pd.DataFrame:
        if not self._is_connected:
            self.connect()
            
        base_query = self._get_query_text()
        
        # Use a subquery to safely apply filtering and slicing
        # wrapping: SELECT * FROM (base_query) AS subquery WHERE ...
        
        conditions = []
        if start_time is not None:
            conditions.append(f"{self.time_column} >= {start_time}")
        if end_time is not None:
            conditions.append(f"{self.time_column} <= {end_time}")
            
        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)
            
        # Construct Limit/Offset
        offset = 0
        limit = None
        
        if start_index is not None:
            offset = start_index
            
        if end_index is not None:
            limit = end_index - offset
            
        if n_samples > 0:
            if limit is not None:
                limit = min(limit, n_samples)
            else:
                limit = n_samples
                
        limit_clause = ""
        if limit is not None:
            limit_clause += f" LIMIT {limit}"
        if offset > 0:
            limit_clause += f" OFFSET {offset}"
            
        # Combine
        final_query = f"SELECT * FROM ({base_query}) AS subquery {where_clause} {limit_clause}"
        
        return pd.read_sql(final_query, self.connection)

    def stream(self) -> Generator[Tuple[float, Dict[str, Any]], None, None]:
        if not self._is_connected:
            self.connect()
            
        query = self._get_query_text()
        
        # Use pandas chunks for iteration
        for chunk in pd.read_sql(query, self.connection, chunksize=self.chunk_size):
            for _, row in chunk.iterrows():
                data_dict = row.to_dict()
                time_val = data_dict.get(self.time_column, 0.0)
                yield time_val, data_dict

