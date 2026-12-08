# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
#
"""Loader for Reflective Memory (RFM) data.

Supports reading and streaming via chunking.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from typing import Any, Dict, Generator, Optional, Tuple

import numpy as np
from typing_extensions import deprecated

from ._base import DataLoader

# Try importing RFMIO from the known project location
# In a real generic library, this driver should be passed in or installed as a separate package
try:
    from fusion_control.loader.rfm.rfmio import RFMIO, DMAContainer, u8array2float
except ImportError:
    RFMIO = None
    DMAContainer = None
    u8array2float = None


def default_u8array2float(arr, swap=True):
    """Fallback implementation of u8array2float"""
    # arr is expected to be bytes or uint8 array
    if isinstance(arr, np.ndarray):
        b = arr.tobytes()
    else:
        b = arr
    f = np.frombuffer(b, dtype=np.float32)
    if swap:
        f = f.byteswap()
    return f[0]


class RfmLoader(DataLoader):
    """Loader for Reflective Memory (RFM) data.
    
    Supports reading and streaming via chunking.
    
    Reads data from RFM hardware in real-time.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize the RfmLoader.
        
        Args:   
            config: Configuration dictionary for the RfmLoader.
                - device_path: Path to RFM device (default /dev/rfm2g0).
                - dma: DMA configuration (base_address, block_size, etc.).
                - rfm: RFM configuration (read_offset).
                - channels: Dict of channel definitions. Each channel: {offset, size, dma_offset, dtype}
                - simulation: If True, use mock/dummy data.
        """
        super().__init__(config)

        self.device_path = self.config.get("device_path", b"/dev/rfm2g0")
        self.dma_conf = self.config.get("dma", {})
        self.rfm_conf = self.config.get("rfm", {})
        self.channels = self.config.get("channels", {})

        self.block_info = {
            block_id: list(channels)
            for block_id, channels in groupby(
                sorted(
                    self.channels.items(), key=lambda x: (x[1]["block"], x[1]["offset"])
                ),  # sort by block and offset
                key=lambda x: x[1]["block"],  # group by block
            )
        }
        self.is_simulation = self.config.get("simulation", False)
        self.converter = u8array2float if u8array2float else default_u8array2float

        self.rfm_client = None
        self.dma = None
        self._thread_pool = None

        # Validation
        if not self.is_simulation and RFMIO is None:
            self.logger.warning("RFMIO module not found. Falling back to simulation mode.")
            self.is_simulation = True

    def connect(self) -> None:
        if self.is_simulation:
            self._is_connected = True
            self.logger.info("Connected to RFM (Simulation Mode)")
            return

        try:
            self.rfm_client = RFMIO(self.device_path)

            base_addr = self.dma_conf.get("BASE_ADDRESS", 0)
            idx = self.dma_conf.get("INDEX", 0)
            block_size = self.dma_conf.get("BLOCK_SIZE", 1024 * 1024)

            dma_address = base_addr + idx * block_size
            self.dma = DMAContainer(dma_address, block_size)

            self.rfm_client.start_dma(self.dma, 1)

            # Create thread pool for parallel channel reads
            # Use max_workers based on number of channels, but cap at reasonable limit
            num_channels = len(self.channels)
            max_workers = min(num_channels, 32) if num_channels > 0 else 4
            self._thread_pool = ThreadPoolExecutor(max_workers=max_workers)

            self._is_connected = True
            self.logger.info(f"Connected to RFM at {self.device_path}, DMA Addr: 0x{dma_address:X}")

        except Exception as e:
            self.logger.error(f"Failed to connect to RFM: {e}")
            raise

    def close(self) -> None:
        if self._thread_pool:
            self._thread_pool.shutdown(wait=True)
            self._thread_pool = None
        if self.rfm_client:
            # self.rfm_client.close() # Assuming it has close, or just let it go
            pass
        self._is_connected = False
        self.logger.info("Closed RFM connection")

    def read(
        self,
        n_samples: int = -1,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        start_index: Optional[int] = None,
        end_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """RFM loader does not support batch reading as it is a real-time device.
        
        Please use stream() for real-time data access.
        """
        raise NotImplementedError(
            "RfmLoader does not support batch reading. Please use stream() for real-time data access."
        )

    def stream(self) -> Generator[Tuple[float, Dict[str, Any]], None, None]:
        """Stream real-time data from RFM."""

        if not self._is_connected:
            self.connect()

        while True:
            t, data = self._read_one_record()
            yield t, data

    def _read_one_channel(self, name: str, info: Dict[str, Any], read_offset: int) -> Tuple[str, np.ndarray]:
        """Read a single channel from RFM. Used for parallel execution."""
        offset = info.get("offset", 0) + read_offset
        size = info.get("size", 4)
        dma_offset = info.get("dma_offset", 0)
        dtype_str = info.get("dtype", "float32")

        self.rfm_client.dma_read(offset, self.dma, size, dma_offset)

        raw_bytes = self.dma.get_data(size)
        # Convert bytes to numpy array
        # Assuming little/big endian swap needed as per original code
        arr = np.asarray(raw_bytes, dtype=np.uint8).view(np.dtype(dtype_str)).byteswap()

        return name, arr

    def _read_one_record(self) -> Tuple[float, Dict[str, Any]]:
        """Read one record from RFM."""
        data = {}
        # NOTE: the block_info is sorted by block_id and offset in ascending order
        for block_id, channels in self.block_info.items():
            first_channel = channels[0][1]
            last_channel = channels[-1][1]
            block_start = self.rfm_conf["READ_OFFSET"] + first_channel["offset"]
            block_size = last_channel["offset"] + last_channel["size"] - first_channel["offset"]

            # read whole block data to DMA
            self.rfm_client.dma_read(block_start, self.dma, block_size, dma_offset=first_channel["dma_offset"])
            raw_bytes = self.dma.get_data(block_size)

            # parse data to numpy array
            for name, info in channels:
                data[name] = np.frombuffer(
                    raw_bytes,
                    dtype=info["dtype"],  # data type
                    offset=info["offset"] - first_channel["offset"],  # relative offset in block
                    count=info["size"] // np.dtype(info["dtype"]).itemsize,  # number of elements
                ).byteswap()

        time_ms = data["time"] * 1000  # convert to milliseconds
        return time_ms, data

    @deprecated("use _read_one_record instead for better performance")
    def _read_one_sample(self, parallel: bool = False) -> Tuple[float, Dict[str, Any]]:
        """Read one sample from RFM."""
        if self.is_simulation:
            # Mock data
            t = time.time() * 1000  # ms
            data = {k: np.random.random(v.get("size", 1) // 4 if "size" in v else 1) for k, v in self.channels.items()}
            return t, data

        # Read time
        read_offset = self.rfm_conf.get("READ_OFFSET", 0)
        self.rfm_client.dma_read(read_offset, self.dma, 4)
        time_ms = self.converter(self.dma.get_data(4), True) * 1000

        # Read channels in parallel
        if parallel and self._thread_pool and len(self.channels) > 0:
            # Submit all channel reads to thread pool
            futures = {
                self._thread_pool.submit(self._read_one_channel, name, info, read_offset): name
                for name, info in self.channels.items()
            }

            # Collect results as they complete
            data_dict = {}
            for future in futures:
                name, arr = future.result()
                data_dict[name] = arr
        else:
            # Fallback to sequential if thread pool not available
            # self.logger.warning("Thread pool not available. Falling back to sequential mode.")
            data_dict = {}
            for name, info in self.channels.items():
                _, arr = self._read_one_channel(name, info, read_offset)
                data_dict[name] = arr

        return time_ms, data_dict
