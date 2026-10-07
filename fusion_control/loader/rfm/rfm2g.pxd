# rfm2g.pxd
cdef extern from "rfm2g_api.h":
    ctypedef struct rfm2ghandle_s: pass
    ctypedef struct RFM2GCONFIG_: pass
    ctypedef rfm2ghandle_s *RFM2GHANDLE
    ctypedef RFM2GCONFIG_ RFM2GCONFIG
    ctypedef int RFM2G_STATUS
    ctypedef int STDRFM2GCALL
    ctypedef unsigned int RFM2G_UINT32
    ctypedef unsigned short int RFM2G_UINT16
    ctypedef unsigned char RFM2G_UINT8
    ctypedef unsigned long long RFM2G_UINT64
    ctypedef signed long long RFM2G_INT64
    ctypedef unsigned char RFM2G_BOOL
    ctypedef RFM2G_UINT16 RFM2G_NODE

    # Open and close 
    cdef STDRFM2GCALL RFM2gOpen(char *DevicePath, RFM2GHANDLE *rh)
    cdef STDRFM2GCALL RFM2gClose(RFM2GHANDLE *rh)

    # Configuration
    cdef STDRFM2GCALL RFM2gGetConfig(RFM2GHANDLE rh, RFM2GCONFIG *Config)
    cdef STDRFM2GCALL RFM2gUserMemory(RFM2GHANDLE rh, volatile void **UserMemoryPtr, RFM2G_UINT64 Offset, RFM2G_UINT32 Pages)
    cdef STDRFM2GCALL RFM2gUserMemoryBytes(RFM2GHANDLE rh, volatile void **UserMemoryPtr, RFM2G_UINT64 Offset, RFM2G_UINT32 Bytes)
    cdef STDRFM2GCALL RFM2gUnMapUserMemory(RFM2GHANDLE rh, volatile void **UserMemoryPtr, RFM2G_UINT32 Pages)
    cdef STDRFM2GCALL RFM2gUnMapUserMemoryBytes(RFM2GHANDLE rh, volatile void **UserMemoryPtr, RFM2G_UINT32 Bytes)
    cdef STDRFM2GCALL RFM2gNodeID(RFM2GHANDLE rh, RFM2G_NODE *NodeIdPtr)
    cdef STDRFM2GCALL RFM2gBoardID(RFM2GHANDLE rh, RFM2G_UINT8 *BoardIdPtr)
    cdef STDRFM2GCALL RFM2gSize(RFM2GHANDLE rh, RFM2G_UINT32 *SizePtr)
    cdef STDRFM2GCALL RFM2gFirst(RFM2GHANDLE rh, RFM2G_UINT32 *FirstPtr)
    cdef STDRFM2GCALL RFM2gDeviceName(RFM2GHANDLE rh, char *NamePtr)
    cdef STDRFM2GCALL RFM2gDllVersion(RFM2GHANDLE rh, char *VersionPtr)
    cdef STDRFM2GCALL RFM2gDriverVersion(RFM2GHANDLE rh, char *VersionPtr)
    cdef STDRFM2GCALL RFM2gGetDMAThreshold(RFM2GHANDLE rh, RFM2G_UINT32 *Threshold)
    cdef STDRFM2GCALL RFM2gSetDMAThreshold(RFM2GHANDLE rh, RFM2G_UINT32 Threshold)
    cdef STDRFM2GCALL RFM2gSetDMAByteSwap(RFM2GHANDLE rh, RFM2G_BOOL byteSwap)
    cdef STDRFM2GCALL RFM2gGetDMAByteSwap(RFM2GHANDLE rh, RFM2G_BOOL *byteSwap)
    cdef STDRFM2GCALL RFM2gSetPIOByteSwap(RFM2GHANDLE rh, RFM2G_BOOL byteSwap)
    cdef STDRFM2GCALL RFM2gGetPIOByteSwap(RFM2GHANDLE rh, RFM2G_BOOL *byteSwap)

    # Data transfer
    cdef STDRFM2GCALL RFM2gRead(RFM2GHANDLE rh, RFM2G_UINT32 Offset, void *Buffer, RFM2G_UINT32 Length)
    cdef STDRFM2GCALL RFM2gWrite(RFM2GHANDLE rh, RFM2G_UINT32 Offset, void *Buffer, RFM2G_UINT32 Length)
    cdef STDRFM2GCALL RFM2gPeek8(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT8  *Value)
    cdef STDRFM2GCALL RFM2gPeek16(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT16 *Value)
    cdef STDRFM2GCALL RFM2gPeek32(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT32 *Value)
    cdef STDRFM2GCALL RFM2gPeek64(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT64 *Value)
    cdef STDRFM2GCALL RFM2gPoke8(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT8 Value)
    cdef STDRFM2GCALL RFM2gPoke16(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT16 Value)
    cdef STDRFM2GCALL RFM2gPoke32(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT32 Value)
    cdef STDRFM2GCALL RFM2gPoke64(RFM2GHANDLE rh, RFM2G_UINT32 Offset, RFM2G_UINT64 Value)