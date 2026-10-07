# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/19
# @maintainer: zhangyapenge@enn.cn
#
"""Interface for TensorRT.

TensorRT 接口封装。

This module provides lightweight helpers to build and run TensorRT engines,
including command execution, engine compilation, buffer management, and inference.

本模块提供构建与推理 TensorRT 引擎的轻量封装，涵盖命令执行、引擎编译、
缓冲区管理与推理流程。

Example:
    Compile and run inference::
        from fusion_control.tools.trt10 import TensorRTIO
        
        trt_io = TensorRTIO()
        trt_io.trtexec("model.onnx", "model.trt", use_fp16=True)
        trt_io.compile("model.trt", buffer_size=1000, batch_size=1, gpu_clock=None)
        outputs = trt_io.infer((input_array,), need_returns=True)

Dependences:

- `tensorRT`: Install in
    https://developer.nvidia.com/nvidia-tensorrt-10x-download,
    and

    - Windows: add `./lib; ./inlcude; ./bin` to the environment variable `$PATH`;
    - Linux: 

        .. code-block:: bash

            cd ./samples/trtexec
            make
            export PATH=./bin{PATH:+:${PATH}}
            export LD_LIBRARY_PATH=./lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

- `tensorrt`: Installed by wheel located in `./python`, or
    `pip install /usr/local/TensorRT-10.9.0.34/python/tensorrt-10.9.0.34-cp312-none-linux_x86_64.whl`
- `pycuda`: `pip install pycuda`, or `conda install -c conda-forge pycuda`.
"""

# %%
import pycuda.driver as cuda
import tensorrt as trt
import numpy as np
from numpy.typing import NDArray
import pycuda.autoinit


# %%
def shell(command: str):
    """Run a command and print outputs.

    运行命令并打印输出。

    Args:
        command (str): The command string to execute.

    Returns:
        None: This function does not return a value.
    """
    
    import subprocess
    process = subprocess.Popen(
        command, 
        shell=True, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE
    )
    output, error = process.communicate()
    
    if output:
        print('[INFO]:')
        print(output.decode())
    if error:
        print('[ERROR]:')
        print(error.decode())


# %% 
class TensorRTIO(object):
    """TensorRT interface for engine creation and inference.

    TensorRT 接口，用于引擎生成与推理。

    Attributes:
        context(trt.IExecutionContext): The execution context of the TensorRT engine.
        d_input(list[cuda.DeviceMemory]): The device memory for inputs.
        d_output(list[cuda.DeviceMemory]): The device memory for outputs.
        stream(cuda.Stream): The CUDA stream for asynchronous execution.
        output(list[NDArray[np.float32]]): The output tensors.
        i(int): The current index in the buffer.
        buffer_size(int): The size of the buffer.
        batch_size(int, optional): The batch size for inference. Default is 1.
        model_info(dict[str, dict]): The information of the model.
        input_names(list[str]): The names of the input tensors.
        output_names(list[str], optional): The names of the output tensors. Default is None.
    """
    
    def __init__(self):
        self.context = None
    
    def trtexec(
        self, 
        source: str,
        target: str,
        opt_shapes: dict = None,
        use_fp16: bool = True,
        test: bool = False
    ):
        """Create a TensorRT engine for an ONNX model.

        为 ONNX 模型创建 TensorRT 引擎。

        Args:
            source (str): Path to the ONNX model file.
            target (str): Output path of the TensorRT engine.
            opt_shapes (dict, optional): Input shape hints for optimization.
                The key is the input name from `OnnxIO.input_names`, and the value is
                a shape string like `1x68` or `8x129x129`.
            use_fp16 (bool): Whether to use FP16 weights.
            test (bool): Whether to test before saving the engine.

        Returns:
            None: This function does not return a value.
        """
        
        if opt_shapes:
            arg_optshapes_list = [
                key + ':' + opt_shapes[key] + ','
                for key in opt_shapes.keys()
            ]

            arg_optshapes: str = ''
            for arg in arg_optshapes_list:
                arg_optshapes += arg

            shell(
                "trtexec "
                f"--onnx={source} "
                f"--optShapes={arg_optshapes[:-1]} "
                f"{'--fp16' if use_fp16 else ''} "
                "--useCudaGraph --useSpinWait "
                f"--saveEngine={target}"
            )
            return
            
        if test:
            shell(
                "trtexec "
                f"--onnx={source} "
                f"--saveEngine={target}"
            )
            return
            
        else:
            shell(
                "trtexec "
                f"--onnx={source} "
                f"{'--fp16' if use_fp16 else ''} "
                "--useCudaGraph --useSpinWait "
                f"--saveEngine={target}"
            )
    
    def compile(
        self,
        engine_path: str,
        buffer_size: int = 1,
        batch_size: int = 1,
        gpu_clock: int = None
    ):
        """Compile a TensorRT engine for inference.

        编译引擎以准备推理。

        Args:
            engine_path (str): Path to the engine file.
            buffer_size (int): Number of samples the buffer can hold.
            batch_size (int): Batch size for inference.
            gpu_clock (int, optional): Lock GPU clock frequency (MHz).

        Returns:
            None: This function does not return a value.
        """
        
        # Lock the GPU frequency
        if type(gpu_clock) == int:
            shell(
                f'sudo nvidia-smi -lgc {gpu_clock}'
            )
        
        # Load serialized engine
        with open(engine_path, "rb") as f:
            engine_data = f.read()
        
        # Create TensorRT runtime and deserialize engine
        runtime = trt.Runtime(trt.Logger(trt.Logger.INFO))
        engine = runtime.deserialize_cuda_engine(engine_data)
        
        # Record model information
        model_info = {}
        input_names = []
        output_names = []
        
        for idx in range(engine.num_io_tensors):
            name = engine.get_tensor_name(idx)
            mode = engine.get_tensor_mode(name)

            op_type = engine.get_tensor_dtype(name)
            shape = engine.get_tensor_shape(name)
            trt_shape = shape
            
            try: _ = shape[0]
            except: shape = (1, )
            
            model_info[name] = {
                'id': idx,
                'mode': mode,
                'dtype': op_type,
                'trt_shape': trt_shape,
                'shape': shape
            }

            if mode == trt.tensorrt.TensorIOMode.INPUT:
                input_names.append(name)
            else:
                output_names.append(name)
        
        # Create execution context
        self.context = engine.create_execution_context() 
        
        # Set input shape
        for name in input_names:
            self.context.set_input_shape(
                name, model_info[name]['trt_shape']
            )
            
        # Calculate size for inputs and outputs
        input_sizes = []
        output_sizes = []
        
        for name in model_info.keys():
            
            if name in input_names:
                input_sizes.append(
                    trt.volume(model_info[name]['shape']) *
                    model_info[name]['dtype'].itemsize
                )
                
            else:
                output_sizes.append(
                    trt.volume(model_info[name]['shape']) *
                    model_info[name]['dtype'].itemsize
                )
        
        # Allocate memory in GPU
        self.d_input = []
        self.d_output = []
        
        for size in input_sizes:
            self.d_input.append(cuda.mem_alloc(size))
        for size in output_sizes:
            self.d_output.append(cuda.mem_alloc(size))
        
        # Create CUDA stream
        self.stream = cuda.Stream()
        
        # Allocate memory for outputs
        self.output = []
        
        idx_start = 1 if batch_size else 0
        for name in output_names:
            self.output.append(
                np.zeros(
                    shape=(buffer_size, ) + 
                        model_info[name]['shape'][idx_start:],
                    dtype=trt.nptype(model_info[name]['dtype'])
                ),
            )
        
        for name, address in zip(input_names, self.d_input):
            self.context.set_tensor_address(name, address)

        for name, address in zip(output_names, self.d_output):
            self.context.set_tensor_address(name, address)
        
        # Record the current idx in the buffer
        self.i = 0
        self.buffer_size = buffer_size
        self.batch_size = batch_size if batch_size else 1
        self.model_info = model_info
        self.input_names = input_names
        self.output_names = output_names
    
    def clear(self):
        """Clear the internal buffer index.

        清空内部缓冲区索引。

        Returns:
            None: This function does not return a value.
        """
        self.i = 0
    
    def infer(
        self, 
        x: tuple[NDArray[np.float32]], 
        need_returns: bool = False
    ) -> None | tuple[NDArray[np.float32]]:
        """Run inference for the specified input batch.

        根据指定输入执行推理。

        Args:
            x (tuple[NDArray[np.float32]]): Input array tuple.
                Shapes must match compiled `TensorRTIO.model_info`.
            need_returns (bool): Whether to return current batch results.

        Returns:
            None | tuple[NDArray[np.float32]]: Output tuple when requested.
        """
        
        if self.i >= self.buffer_size:
            raise BufferError('Out of memory. Use `TensorRTIO.clear()` to clear the buffer or allocate a larger buffersize.')
        
        # Copy input data to device
        for i, input_data in enumerate(x):
            cuda.memcpy_htod_async(
                self.d_input[i], input_data, self.stream
            )
        
        # Run inference
        self.context.execute_async_v3(
            # bindings=[int(p) for p in self.d_input + self.d_output],
            stream_handle=self.stream.handle
        )

        # Synchronize CUDA stream
        self.stream.synchronize()

        # Retrieve output tensors from device memory
        for i, output in enumerate(self.output):
            cuda.memcpy_dtoh_async(
                output[self.i : self.i + self.batch_size], 
                self.d_output[i], 
                self.stream
            )
        
        self.i += self.batch_size

        # Wait for CUDA stream to finish
        self.stream.synchronize()
        
        if need_returns:
            return tuple(
                out[self.i - self.batch_size: self.i]
                for out in self.output
            )
    
    