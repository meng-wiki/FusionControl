# rfmio.pyx
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from cython cimport view
import numpy as np
from rfm2g cimport *

# TODO 使用 DMA 测试读写速度
# TODO 转换大小端

cpdef test_read():
    cdef RFM2GHANDLE handle = NULL
    cdef RFM2G_STATUS status = RFM2gOpen("/dev/rfm2g0", &handle)
    if status:
        raise Exception(f"Failed to open RFM2G device, error code: {status}")
    cdef RFM2G_UINT32 offset = 2048000
    cdef RFM2G_UINT32 length = 4
    cdef RFM2G_UINT8[4] buffer
    status = RFM2gRead(handle, offset, &buffer, length)
    if status:
        raise Exception(f"Failed to read from RFM2G device, error code: {status}")
    print(buffer[0], buffer[1], buffer[2], buffer[3])
    status = RFM2gClose(&handle)
    if status:
        raise Exception(f"Failed to close RFM2G device, error code: {status}")

cdef class DMAContainer:
    cdef volatile RFM2G_UINT8 *pDmaMemory
    cdef RFM2G_UINT64 _base_addr
    cdef RFM2G_UINT32 _buffer_size

    def __cinit__(self, RFM2G_UINT64 base_addr, RFM2G_UINT32 buffer_size):
        self.pDmaMemory = NULL
        self._base_addr = base_addr
        self._buffer_size = buffer_size
    
    @property
    def base_addr(self):
        return self._base_addr
    
    @property
    def buffer_size(self):
        return self._buffer_size

    cpdef RFM2G_UINT8[:] get_data(self, int read_size):
        # cdef RFM2G_UINT8[:] u8_buffer = np.zeros(read_size, dtype=np.uint8)
        # memcpy(u8_buffer, self.pDmaMemory, read_size)
        # return np.asarray(u8_buffer)
        return <RFM2G_UINT8[:read_size]>self.pDmaMemory

cpdef float2u8array(RFM2G_UINT8[:] u8array, float fnumber, bint key):
    cdef RFM2G_UINT8[4] farray
    memcpy(&farray, &fnumber, 4)
    if (key):
        u8array[3] = farray[0]
        u8array[2] = farray[1]
        u8array[1] = farray[2]
        u8array[0] = farray[3]
    else:
        u8array[0] = farray[0]
        u8array[1] = farray[1]
        u8array[2] = farray[2]
        u8array[3] = farray[3]

cpdef float u8array2float(RFM2G_UINT8[:] u8array, bint key):
    cdef float fa = 0
    cdef RFM2G_UINT8[4] uc
    if (key):
        uc[3] = u8array[0]
        uc[2] = u8array[1]
        uc[1] = u8array[2]
        uc[0] = u8array[3]
    else:
        uc[0] = u8array[0]
        uc[1] = u8array[1]
        uc[2] = u8array[2]
        uc[3] = u8array[3]
    memcpy(&fa, &uc, 4)
    return fa

cpdef floatarray2u8array(RFM2G_UINT8[:] u8array, float[:] farray, int farray_size, bint key):
    cdef int i = 0
    for i in range(farray_size):
        float2u8array(u8array[4*i : 4*i+4], farray[i], key)

cpdef u8array2floatarray(RFM2G_UINT8[:] u8array, float[:] farray, int farray_size, bint key):
    cdef int i = 0
    for i in range(farray_size):
        farray[i] = u8array2float(u8array[4*i : 4*i+4], key)

cpdef short u8array2int16(RFM2G_UINT8[:] u8array, bint key):
    cdef short i16 = 0
    if key: i16 = (u8array[0] << 8) | u8array[1]
    else: i16 = (u8array[1] << 8) | u8array[0]
    return i16

cpdef u8array2int16array(RFM2G_UINT8[:] u8array, short[:] int16array, int int16arr_size, bint key):
    cdef int i = 0
    for i in range(int16arr_size):
        int16array[i] = u8array2int16(u8array[2*i : 2*i+2], key)

cdef class RFMIO:
    cdef RFM2GHANDLE handle
    cdef char *device_path
    
    def __cinit__(self, char *device_path):
        self.device_path = device_path
        self.handle = NULL
        cdef int status = RFM2gOpen(device_path, &self.handle)
        if status:
            raise Exception(f"Failed to open RFM2G device, error code: {status}")
        print("RFM2G device opened successfully")
        
    cpdef start_dma(self, DMAContainer dma_container, int threshold):
        cdef int status = RFM2gUserMemory(
            self.handle, 
            <volatile void **>&dma_container.pDmaMemory, 
            dma_container.base_addr | 1, 
            dma_container.buffer_size // 0x10000
        )
        if status:
            raise Exception(f"Failed to set DMA memory, error code: {status}")
        status = RFM2gSetDMAThreshold(self.handle, threshold)
        if status:
            raise Exception(f"Failed to set DMA threshold, error code: {status}")
        print("DMA started successfully")
        print(f"DMA base address: {dma_container.base_addr}")
        print(f"DMA buffer size: {dma_container.buffer_size}")
    
    def __del__(self):
        cdef int status = RFM2gClose(&self.handle)
        if status:
            raise Exception(f"Failed to close RFM2G device, error code: {status}")
        else:
            print("RFM2G device closed successfully")
    
    cpdef pio_read(self, int offset, RFM2G_UINT8[:] buffer, int read_size):
        cdef int status = RFM2gRead(self.handle, offset, <void *>&buffer[0], read_size)
        if status:
            raise Exception(f"Failed to read from RFM2G device by pio, error code: {status}")
    
    cpdef pio_write(self, int offset, RFM2G_UINT8[:] buffer, int write_size):
        cdef int status = RFM2gWrite(self.handle, offset, <void *>&buffer[0], write_size)
        if status:
            raise Exception(f"Failed to write to RFM2G device, error code: {status}")

    cpdef dma_read(self, int offset, DMAContainer dma_container, int read_size, int dma_offset = 0):
        cdef int status = RFM2gRead(self.handle, offset, <void *>dma_container.pDmaMemory + dma_offset, read_size)
        if status:
            raise Exception(f"Failed to read from RFM2G device by dma, error code: {status}")
    
    cpdef dma_write(self, int offset, DMAContainer dma_container, int write_size, int dma_offset = 0):
        cdef int status = RFM2gWrite(self.handle, offset, <void *>dma_container.pDmaMemory + dma_offset, write_size)
        if status:
            raise Exception(f"Failed to write to RFM2G device, error code: {status}")
    
    cpdef get_dma_threshold(self):
        cdef RFM2G_UINT32 threshold = 0
        cdef int status = RFM2gGetDMAThreshold(self.handle, &threshold)
        if status:
            raise Exception(f"Failed to get DMA threshold, error code: {status}")
        print(f"DMA threshold: {threshold}")