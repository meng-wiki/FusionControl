# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
#
from abc import ABC, abstractmethod
from typing import Any, Dict, Generator, Optional, Tuple, Union, List
import logging
import numpy as np

from fusion_control.utils.logger import init_logger


# Helper function to stack multiple fields into a single numpy array
def stack_fields(data: Dict[str, Any], names: Union[str, List[str]] = None) -> Optional[np.ndarray]:
    if names is None or len(names) == 0:
        names = list(data.keys())

    if isinstance(names, str):
        return np.array(data.get(names)) if names in data else None
    elif isinstance(names, list):
        values = [data.get(name) for name in names if name in data]
        if values:
            try:
                return np.hstack(values)
            except Exception as e:
                # self.logger.warning(f"Failed to stack fields {names}: {e}")
                return None
    else:
        return data


class DataLoader(ABC):
    """Abstract base class for data loaders.

    Designed to support streaming and batch reading for simulators and controllers.

    Attributes:
        config: Configuration dictionary for the data loader.
        logger: Logger for the data loader.
        _is_connected: Whether the data loader is connected.

    Methods:
        connect: Establish connection to the data source.
        close: Close connection to the data source.
        read: Read data from the data source.
        stream: Stream data from the data source.
        step: Step through the data loader.
        record: Record data to the loader.
        reset: Reset the loader state.
        __enter__: Enter the context manager.
        __exit__: Exit the context manager.
        _map_data: Map data fields to observation, action, target if names are configured.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = init_logger(self.__class__.__name__)
        self._is_connected = False

    @abstractmethod
    def connect(self) -> None:
        """Establish connection to the data source."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close connection to the data source."""
        pass

    @abstractmethod
    def read(
        self,
        n_samples: int = -1,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        start_index: Optional[int] = None,
        end_index: Optional[int] = None,
    ) -> Union[Dict[str, Any], Any]:
        """Read a specific length of data.

        Args:
            n_samples: Number of samples to read. -1 means read all available.
            start_time: Start timestamp for filtering (inclusive).
            end_time: End timestamp for filtering (inclusive).
            start_index: Start index for slicing (inclusive).
            end_index: End index for slicing (exclusive).

        Returns:
            Data in batch format (e.g., dict of arrays, DataFrame).
        """
        pass

    @abstractmethod
    def stream(self) -> Generator[Tuple[float, Dict[str, Any]], None, None]:
        """Yield data sample by sample.

        Returns:
            Generator yielding (time, data_dict).
        """
        pass

    def step(self) -> Tuple[Optional[float], Dict[str, Any]]:
        """Step through the data loader.
        
        Returns:
            Tuple containing (time, data_dict).
        """
        return next(self.stream())

    def record(self) -> None:
        """Record data to the loader."""
        pass

    def reset(self) -> None:
        """Reset the loader state (e.g. rewind file pointer)."""
        pass

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _map_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Map data fields to observation, action, target if names are configured."""
        mapped_data = data.copy()

        observation_names = self.config.get("observation_names", None)
        action_names = self.config.get("action_names", None)
        target_names = self.config.get("target_names", None)
        state_names = self.config.get("state_names", None)

        mapped_data["observation"] = stack_fields(data, observation_names)
        mapped_data["action"] = stack_fields(data, action_names)
        mapped_data["target"] = stack_fields(data, target_names)
        mapped_data["state"] = stack_fields(data, state_names)

        return mapped_data
