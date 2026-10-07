import numpy as np
from numpy.typing import NDArray

class DMAContainer:
    """
    Define a DMA address and buffer size.
    
    ### Args:
    - `base_addr`: The base address of the DMA.
    - `buffer_size`: The size of the buffer.
    """
    def __init__(self, base_addr: int, buffer_size: int): ...
    
    
    @property
    def base_addr(self) -> int:
        """
        The base address of the DMA.
        """
        
    
    @property
    def buffer_size(self) -> int:
        """
        The buffer size.
        """
        
    
    def get_data(self, count: int) -> NDArray[np.uint8]:
        """
        Get the data (uint8 type) from the DMA.
        
        ### Args:
        - `count`: The number of bytes to get.
        """
        

def u8array2float(u8array: NDArray[np.uint8], key: bool) -> float:
    """
    Convert a uint8 array to a float.
    
    ### Args:
    - `u8array`: The uint8 array.
    - `key`: If `True`, conduct a big-endian conversion.
    """
    

def u8array2floatarray(u8array: NDArray[np.uint8], farray: NDArray[np.float32], farray_size: int, key: bool):
    """
    Convert a uint8 array to a float array.
    
    ### Args:
    - `u8array`: The uint8 array.
    - `farray`: The float array.
    - `farray_size`: The size of the float array.
    - `key`: If `True`, conduct a big-endian conversion.
    """
    
    
def floatarray2u8array(u8array: NDArray[np.uint8], farray: NDArray[np.float32], farray_size: int, key: bool):
    """
    Convert a float array to a uint8 array.
    
    ### Args:
    - `u8array`: The uint8 array.
    - `farray`: The float array.
    - `farray_size`: The size of the float array.
    - `key`: If `True`, conduct a big-endian conversion.
    """
    

def u8array2int16(u8array: NDArray[np.uint8], key: bool) -> int:
    """
    Convert a uint8 array to a int16.
    
    ### Args:
    - `u8array`: The uint8 array.
    - `key`: If `True`, conduct a big-endian conversion.
    """
    

def u8array2int16array(u8array: NDArray[np.uint8], int16array: NDArray[np.int16], int16arr_size: int, key: bool):
    """
    Convert a uint8 array to a int16 array.
    
    ### Args:
    - `u8array`: The uint8 array.
    - `int16array`: The int16 array.
    - `int16arr_size`: The size of the int16 array.
    - `key`: If `True`, conduct a big-endian conversion.
    """
    

def float2u8array(u8array: NDArray[np.uint8], fnumber: float, key: bool):
    """
    Convert a float to a uint8 array.
    
    ### Args:
    - `u8array`: The uint8 array.
    - `fnumber`: The float.
    - `key`: If `True`, conduct a big-endian conversion.
    """
    

class RFMIO:
    """
    The interface to a RFM device.
    
    ### Args:
    - `device_path`: The path to the RFM device.
    """
    def __init__(self, device_path: bytes): ...
    
    
    def start_dma(self, dma_container: DMAContainer, threshold: int):
        """
        Initialize the DMA.
        
        ### Args:
        - `dma_container`: The DMA container.
        - `threshold`: The threshold. The data transfer will be triggered when the number of data in the DMA buffer reaches the threshold.
        """
    
    
    def __del__(self): ...
    
    
    def dma_read(self, offset: int, dma_container: DMAContainer, read_size: int, dma_offset: int = 0):
        """
        Read the data through the DMA. The read data can be accessed by `dma_container.get_data(read_size)`.
        
        ### Args:
        - `offset`: The offset of the RFM.
        - `dma_container`: The DMA container.
        - `read_size`: The number of bytes to read.
        - `dma_offset`: The offset of the dma memory.
        """
        
    
    def dma_write(self, offset: int, dma_container: DMAContainer, write_size: int, dma_offset: int = 0):
        """
        Write the data through the DMA. The data must be written in the `dma_container` first.
        
        ### Args:
        - `offset`: The offset of the RFM.
        - `dma_container`: The DMA container.
        - `write_size`: The number of bytes to write.
        - `dma_offset`: The offset of the dma memory.
        """
        
    
    def pio_read(self, offset: int, buffer: NDArray[np.uint8], read_size: int):
        """
        Read the data through the PIO. The read data will be stored in `buffer`.
        
        ### Args:
        - `offset`: The offset of the RFM.
        - `buffer`: The buffer to store the read data.
        - `read_size`: The number of bytes to read.
        """
        
    
    def pio_write(self, offset: int, buffer: NDArray[np.uint8], write_size: int):
        """
        Write the data through the PIO. The data will be written to the RFM device from `buffer`.
        
        ### Args:
        - `offset`: The offset of the RFM.
        - `buffer`: The buffer to write the data.
        - `write_size`: The number of bytes to write.
        """
        
    
    