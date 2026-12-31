use std::{
    ffi::{CStr, CString, c_char, c_int, c_uint, c_ulonglong, c_void},
    sync::OnceLock,
};

pub type Stream = *mut c_void;
pub type Event = *mut c_void;
type Err = c_int;

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
#[cfg(target_os = "linux")]
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const CUDA_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CUDA_STREAM_NON_BLOCKING: c_uint = 0x1;

macro_rules! cuda_fns {
    ($( $name:ident : fn( $($arg:ty),*) -> Err),+ $(,)?) => {
        #[allow(non_snake_case)]
        #[allow(dead_code)]
        struct Fns { $( $name: unsafe extern "C" fn($($arg),*) -> Err, )+ }
        impl Fns {
            unsafe fn load(h: *mut c_void) -> Option<Self> {
                Some(Self {
                    $( $name: {
                        let sym = CString::new(stringify!($name)).unwrap();
                        // SAFETY: the caller supplies a live CUDA runtime handle.
                        let p = unsafe { libc::dlsym(h, sym.as_ptr()) };
                        if p.is_null() { return None; }
                        // SAFETY: each entry declares the C signature of its named CUDA symbol.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> Err>(p) }
                    },)+
                })
            }
        }
    };
}

cuda_fns! {
    cudaFreeHost:                fn(*mut c_void) -> Err,
    cudaHostAlloc:               fn(*mut *mut c_void, usize, c_uint) -> Err,
    cudaMallocAsync:             fn(*mut *mut c_void, usize, Stream) -> Err,
    cudaFreeAsync:               fn(*mut c_void, Stream) -> Err,
    cudaMemcpyAsync:             fn(*mut c_void, *const c_void, usize, c_int, Stream) -> Err,
    cudaMemcpy2DAsync:           fn(*mut c_void, usize, *const c_void, usize, usize, usize, c_int, Stream) -> Err,
    cudaStreamCreateWithFlags:   fn(*mut Stream, c_uint) -> Err,
    cudaStreamDestroy:           fn(Stream) -> Err,
    cudaStreamSynchronize:       fn(Stream) -> Err,
    cudaStreamWaitEvent:         fn(Stream, Event, c_uint) -> Err,
    cudaEventCreateWithFlags:    fn(*mut Event, c_uint) -> Err,
    cudaEventRecord:             fn(Event, Stream) -> Err,
    cudaEventQuery:              fn(Event) -> Err,
    cudaEventSynchronize:        fn(Event) -> Err,
    cudaEventDestroy:            fn(Event) -> Err,
    cudaSetDevice:               fn(c_int) -> Err,
    cudaGetDevice:               fn(*mut c_int) -> Err,
    cudaMemGetInfo:              fn(*mut usize, *mut usize) -> Err,
}

type GetErrorString = unsafe extern "C" fn(Err) -> *const c_char;

#[derive(Debug)]
pub struct CudaError {
    pub code: i32,
    pub msg: String,
}

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cuda error {}: {}", self.code, self.msg)
    }
}

impl std::error::Error for CudaError {}

impl From<CudaError> for super::transfer::Error {
    fn from(value: CudaError) -> Self {
        Self::Other(Box::new(value))
    }
}

type PrimaryCtxGetState = unsafe extern "C" fn(c_int, *mut c_uint, *mut c_int) -> c_int;
type MemGetAddressRange = unsafe extern "C" fn(*mut c_ulonglong, *mut usize, c_ulonglong) -> c_int;
// cudaGetDriverEntryPointByVersion (CUDA >= 12.5; the only form left in 13) and
// cudaGetDriverEntryPoint (11.3 .. 12.x): resolve a driver symbol through the runtime
type EntryPointByVersion =
    unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_uint, c_ulonglong, *mut c_int) -> Err;
type EntryPoint =
    unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_ulonglong, *mut c_int) -> Err;

pub struct CudaApi {
    f: Fns,
    err_str: GetErrorString,
    /// The driver's `cuDevicePrimaryCtxGetState`, obtained through the
    /// runtime's driver entry-point API: whether a device already has a primary
    /// context, so that selecting it creates nothing. Required: a runtime that
    /// cannot provide it (< 11.3) is not attached.
    primary_ctx_active: PrimaryCtxGetState,
    /// The driver's `cuMemGetAddressRange`, if the runtime provides it.
    mem_range: Option<MemGetAddressRange>,
}

// SAFETY: immutable fn pointers + CUDA runtime API is thread safe
unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

impl CudaApi {
    #[inline]
    fn check(&self, code: Err) -> Result<(), CudaError> {
        if code == 0 {
            return Ok(());
        }
        let msg = unsafe { CStr::from_ptr((self.err_str)(code)) }
            .to_string_lossy()
            .into_owned();
        Err(CudaError { code, msg })
    }
}

impl CudaApi {
    pub fn host_alloc(&self, len: usize) -> Result<*mut u8, CudaError> {
        let mut ptr = std::ptr::null_mut();
        self.check(unsafe { (self.f.cudaHostAlloc)(&mut ptr, len, 0) })?;
        Ok(ptr as *mut u8)
    }

    pub fn free_host(&self, ptr: *mut u8) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaFreeHost)(ptr as *mut c_void) })
    }

    #[cfg(test)]
    pub fn malloc_async(&self, len: usize, s: Stream) -> Result<u64, CudaError> {
        let mut ptr = std::ptr::null_mut();
        self.check(unsafe { (self.f.cudaMallocAsync)(&mut ptr, len, s) })?;
        Ok(ptr as u64)
    }

    #[cfg(test)]
    pub fn free_async(&self, ptr: u64, s: Stream) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaFreeAsync)(ptr as *mut c_void, s) })
    }

    pub fn memcpy_h2d_async(
        &self,
        dst: u64,
        src: *const u8,
        len: usize,
        s: Stream,
    ) -> Result<(), CudaError> {
        self.check(unsafe {
            (self.f.cudaMemcpyAsync)(
                dst as *mut c_void,
                src as *const c_void,
                len,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                s,
            )
        })
    }

    #[cfg(target_os = "linux")]
    pub fn memcpy_d2h_async(
        &self,
        dst: *mut u8,
        src: u64,
        len: usize,
        s: Stream,
    ) -> Result<(), CudaError> {
        // SAFETY: a runtime call, which validates the device address; the caller
        // keeps `dst` valid for `len` bytes until the copy completes
        self.check(unsafe {
            (self.f.cudaMemcpyAsync)(
                dst as *mut c_void,
                src as *const c_void,
                len,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                s,
            )
        })
    }

    /// `height` rows of `width` bytes from host memory at `src`, rows `src_pitch`
    /// apart, to device memory at `dst`, rows `dst_pitch` apart.
    #[allow(clippy::too_many_arguments)]
    pub fn memcpy2d_h2d_async(
        &self,
        dst: u64,
        dst_pitch: usize,
        src: *const u8,
        src_pitch: usize,
        width: usize,
        height: usize,
        s: Stream,
    ) -> Result<(), CudaError> {
        self.check(unsafe {
            (self.f.cudaMemcpy2DAsync)(
                dst as *mut c_void,
                dst_pitch,
                src as *const c_void,
                src_pitch,
                width,
                height,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                s,
            )
        })
    }

    fn stream_create(&self) -> Result<Stream, CudaError> {
        let mut s = std::ptr::null_mut();
        self.check(unsafe {
            (self.f.cudaStreamCreateWithFlags)(&mut s, CUDA_STREAM_NON_BLOCKING)
        })?;
        Ok(s)
    }

    pub fn stream_destroy(&self, s: Stream) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaStreamDestroy)(s) })
    }

    pub fn stream_sync(&self, s: Stream) -> Result<(), CudaError> {
        // SAFETY: a runtime call on a stream handle, which the runtime validates
        self.check(unsafe { (self.f.cudaStreamSynchronize)(s) })
    }

    fn event_create(&self) -> Result<Event, CudaError> {
        let mut e = std::ptr::null_mut();
        self.check(unsafe {
            (self.f.cudaEventCreateWithFlags)(&mut e, CUDA_EVENT_DISABLE_TIMING)
        })?;
        Ok(e)
    }

    pub fn event_record(&self, e: Event, s: Stream) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaEventRecord)(e, s) })
    }

    #[cfg(test)]
    pub fn event_query(&self, e: Event) -> Result<bool, CudaError> {
        match unsafe { (self.f.cudaEventQuery)(e) } {
            0 => Ok(true),
            600 => Ok(false),
            c => {
                self.check(c)?;
                unreachable!()
            }
        }
    }

    pub fn event_sync(&self, e: Event) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaEventSynchronize)(e) })
    }

    pub fn event_destroy(&self, e: Event) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaEventDestroy)(e) })
    }

    #[cfg(test)]
    pub fn stream_wait_event(&self, s: Stream, e: Event) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaStreamWaitEvent)(s, e, 0) })
    }

    /// End of the device allocation holding `ptr`, `None` when the driver can't tell.
    pub fn allocation_end(&self, ptr: u64) -> Option<u64> {
        let (mut base, mut size) = (0, 0);
        let found = unsafe { (self.mem_range?)(&mut base, &mut size, ptr) } == 0;
        found.then_some(base + size as u64)
    }

    pub fn set_device(&self, d: i32) -> Result<(), CudaError> {
        self.check(unsafe { (self.f.cudaSetDevice)(d) })
    }

    /// Whether `device` already has a primary context.
    fn device_is_initialised(&self, device: i32) -> bool {
        let (mut flags, mut active) = (0, 0);
        unsafe { (self.primary_ctx_active)(device, &mut flags, &mut active) == 0 && active != 0 }
    }

    pub fn with_device<T, E: From<CudaError>>(
        &self,
        device: i32,
        cb: impl FnOnce(&DeviceGuard<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut prev = 0;
        self.check(unsafe { (self.f.cudaGetDevice)(&mut prev) })?;
        // selecting a device without a primary context would create one
        let restore = prev != device && self.device_is_initialised(prev);
        self.set_device(device)?;
        let guard = DeviceGuard {
            api: self,
            prev,
            restore,
            _thread_bound: std::marker::PhantomData,
        };
        cb(&guard)
    }

    #[cfg(test)]
    pub fn mem_get_info(&self) -> Result<(usize, usize), CudaError> {
        let mut free = 0;
        let mut total = 0;
        self.check(unsafe { (self.f.cudaMemGetInfo)(&mut free, &mut total) })?;
        Ok((free, total))
    }
}

/// Restores the caller's current device on drop.
pub struct DeviceGuard<'a> {
    api: &'a CudaApi,
    prev: c_int,
    restore: bool,
    /// `cudaSetDevice` is per-thread state: the guard must be dropped on the
    /// thread that created it, so it is `!Send` (raw pointers are `!Send`).
    _thread_bound: std::marker::PhantomData<*mut ()>,
}

impl DeviceGuard<'_> {
    pub fn stream_create(&self) -> Result<Stream, CudaError> {
        self.api.stream_create()
    }

    pub fn event_create(&self) -> Result<Event, CudaError> {
        self.api.event_create()
    }
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        if self.restore {
            let _ = self.api.set_device(self.prev);
        }
    }
}

/// Path of the `libcudart` already mapped in this process, from the dynamic
/// loader's own list (`dl_iterate_phdr`), so it also works where `/proc` is
/// hardened or absent.
#[cfg(target_os = "linux")]
fn find_loaded_cudart() -> Option<CString> {
    unsafe extern "C" fn visit(
        info: *mut libc::dl_phdr_info,
        _size: libc::size_t,
        found: *mut c_void,
    ) -> c_int {
        // SAFETY: dl_iterate_phdr supplies a valid info record for this callback.
        let name = unsafe { (*info).dlpi_name };
        if name.is_null() {
            return 0;
        }
        // SAFETY: the loader provides a NUL-terminated name valid during the callback.
        let name = unsafe { CStr::from_ptr(name) };
        let file = name.to_bytes().rsplit(|&b| b == b'/').next().unwrap_or(&[]);
        // plain `libcudart.so.13` today; older wheels bundled `libcudart-<hash>.so.11.0`
        if file.starts_with(b"libcudart") && file.windows(3).any(|w| w == b".so") {
            // SAFETY: found points to the caller's live Option<CString>.
            unsafe { *(found as *mut Option<CString>) = Some(name.to_owned()) };
            return 1; // stop
        }
        0
    }
    let mut found: Option<CString> = None;
    unsafe { libc::dl_iterate_phdr(Some(visit), &mut found as *mut _ as *mut c_void) };
    found
}

#[cfg(not(target_os = "linux"))]
fn find_loaded_cudart() -> Option<CString> {
    None
}

pub fn api() -> Option<&'static CudaApi> {
    static API: OnceLock<CudaApi> = OnceLock::new();
    if let Some(api) = API.get() {
        return Some(api);
    }
    let api = unsafe {
        let path = find_loaded_cudart()?;
        let h = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if h.is_null() {
            return None;
        }
        let f = Fns::load(h)?;
        let sym = CString::new("cudaGetErrorString").unwrap();
        let p = libc::dlsym(h, sym.as_ptr());
        if p.is_null() {
            return None;
        }
        let driver_symbol = |sym: &str| -> *mut c_void {
            let name = CString::new(sym).unwrap();
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let by_version = CString::new("cudaGetDriverEntryPointByVersion").unwrap();
            let p = libc::dlsym(h, by_version.as_ptr());
            if !p.is_null() {
                // 12000: the CUDA 12.0 ABI; neither symbol has a newer revision
                let get = std::mem::transmute::<*mut c_void, EntryPointByVersion>(p);
                if get(name.as_ptr(), &mut ptr, 12000, 0, std::ptr::null_mut()) != 0 {
                    ptr = std::ptr::null_mut();
                }
            }
            if ptr.is_null() {
                let legacy = CString::new("cudaGetDriverEntryPoint").unwrap();
                let p = libc::dlsym(h, legacy.as_ptr());
                if !p.is_null() {
                    let get = std::mem::transmute::<*mut c_void, EntryPoint>(p);
                    if get(name.as_ptr(), &mut ptr, 0, std::ptr::null_mut()) != 0 {
                        ptr = std::ptr::null_mut();
                    }
                }
            }
            ptr
        };
        let primary = driver_symbol("cuDevicePrimaryCtxGetState");
        if primary.is_null() {
            return None;
        }
        let mem_range = driver_symbol("cuMemGetAddressRange");
        CudaApi {
            f,
            err_str: std::mem::transmute::<*mut c_void, GetErrorString>(p),
            primary_ctx_active: std::mem::transmute::<*mut c_void, PrimaryCtxGetState>(primary),
            mem_range: (!mem_range.is_null())
                .then(|| std::mem::transmute::<*mut c_void, MemGetAddressRange>(mem_range)),
        }
    };
    let _ = API.set(api);
    API.get()
}

#[cfg(test)]
mod test {
    use super::{CudaApi, api};

    fn cuda_or_skip() -> Option<&'static CudaApi> {
        // No framework in this process: map a runtime the way `import torch`
        // would (handle intentionally kept), then let `api()` attach to it.
        if let Some(path) = std::env::var_os("SAFETENSORS_TEST_CUDART") {
            let c = std::ffi::CString::new(path.into_encoded_bytes()).unwrap();
            unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW) };
        }
        match api() {
            Some(api) => Some(api),
            None => {
                if std::env::var_os("ENFORCE_CUDA_TEST").is_some() {
                    panic!(
                        "ENFORCE_CUDA_TEST is set but no CUDA runtime is mapped; \
                         set SAFETENSORS_TEST_CUDART=/path/to/libcudart.so"
                    );
                }
                eprintln!("skipped: no CUDA runtime mapped in this process");
                None
            }
        }
    }

    #[test]
    fn test_idempotent_api_load() {
        let a = api();
        let b = api();
        assert_eq!(a.is_some(), b.is_some())
    }

    #[test]
    fn test_gpu_roundtrip() {
        let Some(api) = cuda_or_skip() else { return };
        api.with_device(0, |d| {
            let s = d.stream_create().unwrap();
            let (free0, _) = api.mem_get_info().unwrap();

            let host = api.host_alloc(4096).unwrap();
            unsafe { std::slice::from_raw_parts_mut(host, 4096) }.fill(0xAB);
            let dev = api.malloc_async(4096, s).unwrap();
            api.memcpy_h2d_async(dev, host, 4096, s).unwrap();
            let e = d.event_create().unwrap();
            api.event_record(e, s).unwrap();
            api.event_sync(e).unwrap();
            assert!(api.event_query(e).unwrap());

            api.free_async(dev, s).unwrap();
            api.event_record(e, s).unwrap();
            api.event_sync(e).unwrap();

            let (free1, _) = api.mem_get_info().unwrap();
            assert!(
                free1 + (16 << 20) >= free0,
                "device memory not released after free"
            );

            api.stream_wait_event(s, e).unwrap();
            api.free_host(host)
        })
        .unwrap();
    }
}
