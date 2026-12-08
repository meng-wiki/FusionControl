# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
#
"""DataLoader class for MDSplus data.

Supports reading and streaming via chunking.
"""

from typing import Any, Dict, Generator, Optional, Tuple, Union

import ml_collections
import numpy as np
import pandas as pd
import os
import scipy.io

try:
    import mdsthin as MDSplus
except ImportError:
    try:
        import MDSplus  # type: ignore
    except ImportError:
        MDSplus = None

from ._base import DataLoader


class MdsLoader(DataLoader):
    """DataLoader class for MDSplus data.

    Supports reading and streaming via chunking.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize the MdsLoader.

        Args:
            config: Configuration dictionary for the MdsLoader:

                - tree_name: MDSplus tree name.
                - addr: MDSplus address.
                - shot_number: Shot number.
                - nodes_config: Dict mapping alias/name to node path, e.g. {'ip': '\\ip', 'time': '\\dim_of(\\ip)'}
                    OR just a list of node paths.
                - time_node: Node path to use as time reference (optional).
                - start_time: Start time for filtering (inclusive). Default is None.
                - end_time: End time for filtering (inclusive). Default is None.
                - delta: Time delta for filtering (optional). Default is None.

        """
        super().__init__(config)
        if MDSplus is None:
            raise ImportError("MDSplus package is not installed.")

        self.tree_name = self.config.get("tree")
        self.addr = self.config.get("addr")
        self.shot_number = self.config.get("shot")
        self.nodes_config = self.config.get("nodes", {})
        self.time_node = self.config.get("time_node")

        # Time context (instance attributes)
        # - If provided, used by both read()/stream() when the caller does not explicitly pass parameters.
        # - When both start_time and end_time are set, _fetch_all() will call settimecontext().
        self.start_time: Optional[float] = self.config.get("start_time")
        self.end_time: Optional[float] = self.config.get("end_time")
        self.delta: Optional[float] = self.config.get("delta")

        self.connection = None  # MDSplus connection or Tree object
        self.tree_obj = None

        self._data_cache = None

    def connect(self) -> None:
        if self.tree_obj is None:
            try:
                # Assume local access or distributed access handled by environment variables
                self.connection = MDSplus.Connection(self.addr)
                self.tree_obj = self.connection.openTree(self.tree_name, self.shot_number)
                self._is_connected = True
                self.logger.info(f"Opened MDSplus tree: {self.tree_name}, shot: {self.shot_number}")
            except Exception as e:
                self.logger.error(f"Failed to open MDSplus tree: {e}")
                raise

    def close(self) -> None:
        # MDSplus Tree objects don't strictly need closing in Python usually, but good practice if using Connection
        self.tree_obj = None
        self._is_connected = False
        self._data_cache = None

    def _fetch_all(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Fetch all data from the MDSplus tree.

        Returns:
            Dict containing the fetched data, format: {node_name: {'data': np.ndarray, 'time': np.ndarray}, ...}
        """
        if self._data_cache is not None:
            return self._data_cache

        if not self._is_connected:
            self.connect()

        data_dict = {}

        # Apply MDSplus time context once per fetch (if enabled)
        if self.start_time is not None and self.end_time is not None:
            try: # D0 适配不同频率采样
                self.connection.get(f"settimecontext({self.start_time}, {self.end_time}, {self.delta}D0)")
            except Exception as e:
                self.logger.warning(
                    f"Failed to set time context ({self.start_time}, {self.end_time}, {self.delta}): {e}"
                )

        # Helper to get node data
        def get_data(path):
            try:
                node = self.connection.get(r"\{}".format(path))
                time = self.connection.get("dim_of(\\{})".format(path)).data()
                return np.array(node.data()), np.array(time)
            except Exception as e:
                self.logger.warning(f"Failed to read node {path}: {e}")
                return None, None

        # If nodes is a dict: alias -> path
        if isinstance(self.nodes_config, dict):
            for alias, path in self.nodes_config.items():
                result = get_data(path)
                if result[0] is not None and result[1] is not None:
                    data_dict[alias] = {'data': result[0], 'time': result[1]}
        elif isinstance(self.nodes_config, ml_collections.ConfigDict):
            for alias, path in self.nodes_config.items():
                if isinstance(path, list):
                    for p in path:
                        result = get_data(p)
                        if result[0] is not None and result[1] is not None:
                            data_dict[p] = {'data': result[0], 'time': result[1]}
                else:
                    result = get_data(path)
                    if result[0] is not None and result[1] is not None:
                        data_dict[alias] = {'data': result[0], 'time': result[1]}
        # If nodes is list
        elif isinstance(self.nodes_config, list):
            for path in self.nodes_config:
                result = get_data(path)
                if result[0] is not None and result[1] is not None:
                    data_dict[path] = {'data': result[0], 'time': result[1]}

        self._data_cache = data_dict
        return data_dict

    def read(
        self,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Read data from the MDSplus tree.

        Args:
            start_time: Start timestamp for filtering (inclusive).
            end_time: End timestamp for filtering (inclusive).

        Returns:
            Dict containing the read data.
        """
        data_dict = self._fetch_all()

        if start_time is None:
            start_time = self.start_time
        if end_time is None:
            end_time = self.end_time

        # Helper function: compute slice indices for a given time array
        def get_slice_indices(t_arr: np.ndarray, start_time: Optional[float], end_time: Optional[float]) -> tuple:
            """根据时间数组计算切片索引"""
            length = len(t_arr)
            idx_start = 0
            idx_end = length
            
            if start_time is not None or end_time is not None:
                mask = np.ones(length, dtype=bool)
                if start_time is not None:
                    mask &= t_arr >= start_time
                if end_time is not None:
                    mask &= t_arr <= end_time
                
                valid_indices = np.where(mask)[0]
                if len(valid_indices) > 0:
                    idx_start = valid_indices[0]
                    idx_end = valid_indices[-1] + 1
                else:
                    idx_start = 0
                    idx_end = 0
            
            return idx_start, idx_end

        # Perform slicing: each data uses its own time array
        sliced_result = {}
        for k, item in data_dict.items():
            if not isinstance(item, dict):
                sliced_result[k] = item
                continue
            
            data_arr = item['data']
            time_arr = item['time']
            
            if data_arr is None or not isinstance(data_arr, (np.ndarray, list)):
                sliced_result[k] = item
                continue
            
            # 使用该数据自己的时间数组计算切片索引
            if time_arr is not None and isinstance(time_arr, np.ndarray):
                idx_start, idx_end = get_slice_indices(time_arr, start_time, end_time)
            else:
                # 无时间信息，不切片
                idx_start = 0
                idx_end = len(data_arr)
            
            # 执行切片
            if idx_start < idx_end:
                sliced_result[k] = {
                    'data': data_arr[idx_start:idx_end],
                    'time': time_arr[idx_start:idx_end] if time_arr is not None else None
                }
            else:
                sliced_result[k] = {
                    'data': data_arr[0:0],
                    'time': time_arr[0:0] if time_arr is not None else None
                }
        
        return sliced_result

    def to_dataframe(
        self,
        data: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        align_mode: str = "default",
    ) -> pd.DataFrame:
        """
        由于不同节点可能有不同的采样频率，此方法支持多种时间对齐模式。

        Args:
            data: 结果字典，格式为 {node_name: {'data': np.ndarray, 'time': np.ndarray}, ...}。
            align_mode: 时间对齐模式，支持:
                - "default": 不插值，每个节点单独成列（适用于等长数据）
                - "longest": 以最长的时间序列为基准进行插值
                - "shortest": 以最短的时间序列为基准进行插值

        Returns:
            pd.DataFrame: 转换后的 DataFrame，包含 'time' 列和各节点数据列。

        Raises:
            ValueError: 当 align_mode="separate" 且各节点数据长度不一致时。
        """
        if not data:
            return pd.DataFrame()

        # 收集所有有效的时间和数据数组
        valid_entries = {}
        for k, item in data.items():
            if isinstance(item, dict) and 'data' in item and 'time' in item:
                data_arr = item['data']
                time_arr = item['time']
                if data_arr is None or time_arr is None:
                    continue
                data_arr = np.asarray(data_arr)
                time_arr = np.asarray(time_arr)
                # 检查维度，非一维数据直接抛出异常
                if data_arr.ndim != 1 or time_arr.ndim != 1:
                    raise ValueError(
                        f"节点 {k} 维度不统一：data.ndim={data_arr.ndim}, time.ndim={time_arr.ndim}，要求均为1维"
                    )
                if len(data_arr) > 0 and len(time_arr) > 0:
                    valid_entries[k] = {'data': data_arr, 'time': time_arr}

        if not valid_entries:
            return pd.DataFrame()

        if align_mode == "default":
            # 不插值模式：要求所有数据长度一致
            lengths = [len(v['data']) for v in valid_entries.values()]
            if len(set(lengths)) > 1:
                raise ValueError(
                    f"align_mode='default' 要求所有节点数据长度一致，"
                    f"但实际长度为: {dict(zip(valid_entries.keys(), lengths))}"
                )
            
            # 使用第一个节点的时间作为公共时间
            first_key = next(iter(valid_entries))
            result_dict = {'time': valid_entries[first_key]['time']}
            for k, v in valid_entries.items():
                result_dict[k] = v['data']
            return pd.DataFrame(result_dict)

        # 插值模式：计算统一的时间轴
        all_times = [v['time'] for v in valid_entries.values()]
        
        if align_mode == "longest":
            # 以最长序列的时间范围为基准
            ref_time = max(all_times, key=len)
            unified_time = ref_time
        elif align_mode == "shortest":
            # 以最短序列的时间范围为基准
            ref_time = min(all_times, key=len)
            unified_time = ref_time
        else:
            raise ValueError(
                f"不支持的 align_mode: '{align_mode}'，"
                f"支持的模式: 'default', 'longest', 'shortest'"
            )

        # 对所有数据进行插值
        result_dict = {'time': unified_time}
        for k, v in valid_entries.items():
            try:
                interpolated = np.interp(unified_time, v['time'], v['data'])
                result_dict[k] = interpolated
            except Exception as e:
                self.logger.warning(f"插值节点 {k} 失败: {e}")
                continue

        return pd.DataFrame(result_dict)

    def save_to_mat(
        self, 
        data: Union[Dict[str, np.ndarray], pd.DataFrame], 
        save_path: str
    ) -> None:
        """Save data to MATLAB .mat file.

        Args:
            data: Data to save (dict or DataFrame).
            save_path: Directory path to save the file.
        """
        try:
            # create save path if not exists
            os.makedirs(save_path, exist_ok=True)

            # build full file path
            file_path = os.path.join(save_path, f'{self.shot_number}_data.mat')

            # if data is a DataFrame, convert to dict
            if isinstance(data, pd.DataFrame):
                data_dict = {col: data[col].values for col in data.columns}
            elif isinstance(data, dict):
                data_dict = data
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

            # save to .mat file
            scipy.io.savemat(file_path, data_dict)
            self.logger.info(f"Data saved to {file_path}")

        except Exception as e:
            self.logger.error(f"Failed to save data to {file_path}: {e}")

    def save_to_csv(
        self, 
        data: Union[Dict[str, np.ndarray], pd.DataFrame], 
        save_path: str,
        index: bool = False
    ) -> None:
        """Save data to CSV file.

        Args:
            data: Data to save (dict or DataFrame).
            save_path: Directory path to save the file.
            index: Whether to write row names (index). Default is False.
        """
        try:
            # create save path if not exists
            os.makedirs(save_path, exist_ok=True)

            # build full file path
            file_path = os.path.join(save_path,f'{self.shot_number}_data.csv')

            # if data is a dict, convert to DataFrame
            if isinstance(data, dict):
                data_df = self.to_dataframe(data)
            elif isinstance(data, pd.DataFrame):
                data_df = data
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

            # save to CSV
            data_df.to_csv(file_path, index=index)
            self.logger.info(f"Data saved to {file_path}")

        except Exception as e:
            self.logger.error(f"Failed to save data to {file_path}: {e}")

    def stream(
        self,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        align_mode: str = "shortest",
    ) -> Generator[Tuple[float, Dict[str, Any]], None, None]:
        """Stream data sample by sample.

        Args:
            start_time: Start timestamp for filtering (inclusive). 如果为 None，使用实例的 start_time。
            end_time: End timestamp for filtering (inclusive). 如果为 None，使用实例的 end_time。
            align_mode: time axis alignment mode
        Yields:
            Tuple of (time, data_dict) for each sample.
        """
        data_dict = self.read(start_time=start_time,end_time=end_time)
        data_df = self.to_dataframe(data=data_dict,align_mode=align_mode)
        if data_df.empty:
            return

        # 逐行迭代 DataFrame
        for _, row in data_df.iterrows():
            time_val = row.get('time', 0.0)
            step_data = row.to_dict()
            yield time_val, step_data
