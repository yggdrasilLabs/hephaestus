//! ONNX external data discovery.
//!
//! Models over protobuf's 2 GB limit keep their weights in one or more
//! external data files next to `model.onnx` (usually `model.onnx_data`).
//! Each tensor stored that way names its file in an `external_data`
//! entry with the key `location`, relative to the directory of the
//! model file. ONNX Runtime fails to load the model if any of those
//! files is missing, so every resolve tier must fetch them too.
//!
//! [`external_data_files()`] reads those locations straight from the
//! protobuf wire format. It walks only the messages that can hold
//! tensors and seeks over everything else, so an inline 2 GB
//! `raw_data` field is skipped, not read.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Component, Path};

use crate::error::ResolveError;

/// Deepest message nesting accepted (graphs nested in node attributes).
const MAX_DEPTH: u32 = 64;

/// Largest `external_data` entry read into memory. Real entries are a
/// short key and a file name or a number.
const MAX_ENTRY_LEN: u64 = 64 * 1024;

/// The ONNX messages walked while looking for tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Message {
    Model,
    Graph,
    Node,
    Attribute,
    Function,
    SparseTensor,
    Tensor,
}

impl Message {
    /// The message type of `field`, if it is one that can hold tensors.
    ///
    /// Field numbers come from `onnx.proto`.
    const fn child(self, field: u64) -> Option<Self> {
        match (self, field) {
            // ModelProto.graph, AttributeProto.g, AttributeProto.graphs
            (Self::Model, 7) | (Self::Attribute, 6 | 11) => Some(Self::Graph),
            // ModelProto.functions
            (Self::Model, 25) => Some(Self::Function),
            // GraphProto.node, FunctionProto.node
            (Self::Graph, 1) | (Self::Function, 7) => Some(Self::Node),
            // GraphProto.initializer, AttributeProto.t, AttributeProto.tensors,
            // SparseTensorProto.values, SparseTensorProto.indices
            (Self::Graph, 5) | (Self::Attribute, 5 | 10) | (Self::SparseTensor, 1 | 2) => {
                Some(Self::Tensor)
            }
            // GraphProto.sparse_initializer, AttributeProto.sparse_tensor(s)
            (Self::Graph, 15) | (Self::Attribute, 22 | 23) => Some(Self::SparseTensor),
            // NodeProto.attribute
            (Self::Node, 5) => Some(Self::Attribute),
            _ => None,
        }
    }
}

/// `TensorProto.external_data` field number.
const TENSOR_EXTERNAL_DATA: u64 = 13;

/// List the external data files an ONNX model file refers to.
///
/// Returns each distinct `location`, in sorted order, as a relative path
/// with `/` separators. The paths are relative to the directory that
/// holds the model file. A model with all weights inline returns an
/// empty list.
///
/// # Errors
///
/// Returns [`ResolveError::InvalidModelFile`] if the file is not a valid
/// ONNX protobuf or a location is not a plain relative path (absolute,
/// or containing `..`), and [`ResolveError::Io`] if the file cannot be
/// read.
pub(crate) async fn external_data_files(onnx_path: &Path) -> Result<Vec<String>, ResolveError> {
    let path = onnx_path.to_path_buf();
    tokio::task::spawn_blocking(move || scan_file(&path))
        .await
        .map_err(std::io::Error::other)?
}

/// Join a location from [`external_data_files()`] to the model file's
/// relative path, giving the location's path relative to the model root.
///
/// `sibling_path("onnx/model.onnx", "model.onnx_data")` is
/// `"onnx/model.onnx_data"`.
pub(crate) fn sibling_path(onnx_rel: &str, location: &str) -> String {
    match onnx_rel.rsplit_once('/') {
        Some((dir, _)) => format!("{dir}/{location}"),
        None => location.to_owned(),
    }
}

/// Blocking body of [`external_data_files()`].
fn scan_file(path: &Path) -> Result<Vec<String>, ResolveError> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    scan(file, len)
        .map_err(|reason| ResolveError::InvalidModelFile(format!("{}: {reason}", path.display())))
}

/// Collect the locations from a model of `len` bytes.
fn scan<R: Read + Seek>(inner: R, len: u64) -> Result<Vec<String>, String> {
    let mut wire = Wire {
        r: BufReader::new(inner),
        pos: 0,
    };
    let mut locations = BTreeSet::new();
    walk(&mut wire, len, Message::Model, 0, &mut locations)?;
    Ok(locations.into_iter().collect())
}

/// A buffered protobuf reader that tracks its own offset, so skipping a
/// field never costs a system call unless it leaves the buffer.
struct Wire<R> {
    r: BufReader<R>,
    pos: u64,
}

impl<R: Read + Seek> Wire<R> {
    /// Read a base-128 varint.
    fn varint(&mut self) -> Result<u64, String> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let mut byte = [0u8; 1];
            self.r
                .read_exact(&mut byte)
                .map_err(|e| format!("truncated varint at byte {}: {e}", self.pos))?;
            self.pos += 1;
            value |= u64::from(byte[0] & 0x7f) << shift;
            if byte[0] & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(format!("varint longer than 10 bytes at byte {}", self.pos))
    }

    /// Skip `n` bytes. The caller checks `n` against the message end.
    fn skip(&mut self, n: u64) -> Result<(), String> {
        let offset = i64::try_from(n).map_err(|_| format!("field length {n} too large"))?;
        self.r
            .seek_relative(offset)
            .map_err(|e| format!("seek: {e}"))?;
        self.pos += n;
        Ok(())
    }

    /// Read `n` bytes into memory.
    fn bytes(&mut self, n: u64) -> Result<Vec<u8>, String> {
        let len = usize::try_from(n).map_err(|_| format!("field length {n} too large"))?;
        let mut buf = vec![0u8; len];
        self.r
            .read_exact(&mut buf)
            .map_err(|e| format!("truncated field at byte {}: {e}", self.pos))?;
        self.pos += n;
        Ok(buf)
    }
}

/// Walk one message that ends at byte offset `end`, collecting locations.
fn walk<R: Read + Seek>(
    w: &mut Wire<R>,
    end: u64,
    message: Message,
    depth: u32,
    out: &mut BTreeSet<String>,
) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err(format!("messages nested deeper than {MAX_DEPTH}"));
    }
    while w.pos < end {
        let key = w.varint()?;
        let field = key >> 3;
        match key & 7 {
            0 => {
                w.varint()?;
            }
            1 => w.skip(8)?,
            5 => w.skip(4)?,
            2 => {
                let len = w.varint()?;
                let child_end = w
                    .pos
                    .checked_add(len)
                    .filter(|e| *e <= end)
                    .ok_or_else(|| format!("field {field} overruns its message"))?;
                if message == Message::Tensor && field == TENSOR_EXTERNAL_DATA {
                    if len > MAX_ENTRY_LEN {
                        return Err(format!("external_data entry of {len} bytes"));
                    }
                    if let Some(location) = location_entry(&w.bytes(len)?)? {
                        out.insert(location);
                    }
                } else if let Some(child) = message.child(field) {
                    walk(w, child_end, child, depth + 1, out)?;
                } else {
                    w.skip(len)?;
                }
            }
            wire => return Err(format!("unsupported wire type {wire} in field {field}")),
        }
    }
    if w.pos == end {
        Ok(())
    } else {
        Err(format!("field overruns its message at byte {}", w.pos))
    }
}

/// Parse a `StringStringEntryProto`. Returns its value if the key is
/// `location`, after checking it is a plain relative path.
fn location_entry(buf: &[u8]) -> Result<Option<String>, String> {
    let mut rest = buf;
    let mut key = None;
    let mut value = None;
    while !rest.is_empty() {
        let tag = slice_varint(&mut rest)?;
        if tag & 7 != 2 {
            return Err(format!("unexpected wire type {} in external_data", tag & 7));
        }
        let n = usize::try_from(slice_varint(&mut rest)?)
            .ok()
            .filter(|n| *n <= rest.len())
            .ok_or("truncated external_data string")?;
        let (bytes, tail) = rest.split_at(n);
        rest = tail;
        match tag >> 3 {
            1 => key = Some(bytes),
            2 => value = Some(bytes),
            _ => {}
        }
    }

    if key != Some(b"location".as_slice()) {
        return Ok(None);
    }
    let location = std::str::from_utf8(value.unwrap_or_default())
        .map_err(|_| "external data location is not UTF-8".to_owned())?;
    check_location(location)?;
    Ok(Some(location.to_owned()))
}

/// Reject locations that would escape the model directory.
fn check_location(location: &str) -> Result<(), String> {
    let plain = !location.is_empty()
        && !location.contains('\\')
        && Path::new(location)
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
    if plain {
        Ok(())
    } else {
        Err(format!(
            "external data location '{location}' is not a plain relative path"
        ))
    }
}

/// Read a base-128 varint from the front of a slice.
fn slice_varint(buf: &mut &[u8]) -> Result<u64, String> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = buf.split_first().ok_or("truncated varint")?;
        *buf = rest;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err("varint longer than 10 bytes".to_owned())
}

/// Builders for ONNX protobuf bytes, shared by this crate's tests.
#[cfg(test)]
pub(crate) mod test_support {
    /// Encode a base-128 varint.
    pub(crate) fn varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push(u8::try_from(v & 0x7f).unwrap_or_default() | 0x80);
            v >>= 7;
        }
        out.push(u8::try_from(v).unwrap_or_default());
    }

    /// Encode a length-delimited field.
    pub(crate) fn field(number: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint(number << 3 | 2, &mut out);
        varint(payload.len() as u64, &mut out);
        out.extend_from_slice(payload);
        out
    }

    /// A `StringStringEntryProto`.
    pub(crate) fn entry(key: &str, value: &str) -> Vec<u8> {
        [field(1, key.as_bytes()), field(2, value.as_bytes())].concat()
    }

    /// A `TensorProto` with its data in `location`.
    pub(crate) fn external_tensor(name: &str, location: &str) -> Vec<u8> {
        [
            field(8, name.as_bytes()),
            field(13, &entry("location", location)),
            field(13, &entry("offset", "0")),
            field(13, &entry("length", "16")),
            // data_location = EXTERNAL
            vec![14 << 3, 1],
        ]
        .concat()
    }

    /// A `ModelProto` whose graph has one external initializer per location.
    pub(crate) fn model_with_external_data(locations: &[&str]) -> Vec<u8> {
        let graph: Vec<u8> = locations
            .iter()
            .flat_map(|loc| field(5, &external_tensor("w", loc)))
            .collect();
        [vec![1 << 3, 8], field(7, &graph)].concat()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{entry, external_tensor, field, model_with_external_data};
    use super::*;
    use std::io::Cursor;

    fn scan(bytes: &[u8]) -> Result<Vec<String>, String> {
        super::scan(Cursor::new(bytes), bytes.len() as u64)
    }

    #[test]
    fn inline_model_has_no_external_data() {
        let tensor = [field(8, b"w"), field(9, &[0u8; 4096])].concat();
        let model = field(7, &field(5, &tensor));
        assert_eq!(scan(&model), Ok(vec![]));
    }

    #[test]
    fn empty_file_has_no_external_data() {
        assert_eq!(scan(&[]), Ok(vec![]));
    }

    #[test]
    fn initializer_locations_are_found_and_deduplicated() {
        let model = model_with_external_data(&["model.onnx_data", "model.onnx_data", "b.bin"]);
        assert_eq!(
            scan(&model),
            Ok(vec!["b.bin".to_owned(), "model.onnx_data".to_owned()])
        );
    }

    #[test]
    fn constant_node_and_subgraph_tensors_are_found() {
        // Node with a tensor attribute and a subgraph attribute holding
        // its own external initializer.
        let subgraph = field(5, &external_tensor("sub", "sub.bin"));
        let attribute = [
            field(1, b"value"),
            field(5, &external_tensor("c", "const.bin")),
            field(6, &subgraph),
        ]
        .concat();
        let node = [field(4, b"Constant"), field(5, &attribute)].concat();
        let model = field(7, &field(1, &node));
        assert_eq!(
            scan(&model),
            Ok(vec!["const.bin".to_owned(), "sub.bin".to_owned()])
        );
    }

    #[test]
    fn sparse_initializer_values_are_found() {
        let sparse = field(1, &external_tensor("v", "sparse.bin"));
        let model = field(7, &field(15, &sparse));
        assert_eq!(scan(&model), Ok(vec!["sparse.bin".to_owned()]));
    }

    #[test]
    fn non_location_entries_are_ignored() {
        let tensor = field(13, &entry("checksum", "abc"));
        let model = field(7, &field(5, &tensor));
        assert_eq!(scan(&model), Ok(vec![]));
    }

    #[test]
    fn nested_location_paths_are_allowed() {
        let model = model_with_external_data(&["weights/part1.bin"]);
        assert_eq!(scan(&model), Ok(vec!["weights/part1.bin".to_owned()]));
    }

    #[test]
    fn parent_dir_location_is_rejected() {
        let model = model_with_external_data(&["../../etc/passwd"]);
        assert!(scan(&model).is_err());
    }

    #[test]
    fn absolute_location_is_rejected() {
        let model = model_with_external_data(&["/etc/passwd"]);
        assert!(scan(&model).is_err());
    }

    #[test]
    fn empty_location_is_rejected() {
        let model = model_with_external_data(&[""]);
        assert!(scan(&model).is_err());
    }

    #[test]
    fn truncated_model_is_rejected() {
        let model = model_with_external_data(&["model.onnx_data"]);
        assert!(scan(&model[..model.len() - 3]).is_err());
    }

    #[test]
    fn group_wire_type_is_rejected() {
        assert!(scan(b"cached").is_err());
    }

    #[test]
    fn sibling_path_in_root() {
        assert_eq!(
            sibling_path("model.onnx", "model.onnx_data"),
            "model.onnx_data"
        );
    }

    #[test]
    fn sibling_path_in_subdir() {
        assert_eq!(
            sibling_path("onnx/model.onnx", "model.onnx_data"),
            "onnx/model.onnx_data"
        );
    }

    #[tokio::test]
    async fn external_data_files_reads_from_disk() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, model_with_external_data(&["model.onnx_data"])).unwrap();

        let locations = external_data_files(&path).await.unwrap();

        assert_eq!(locations, vec!["model.onnx_data".to_owned()]);
    }

    #[tokio::test]
    async fn external_data_files_reports_invalid_model() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, b"cached").unwrap();

        let err = external_data_files(&path).await.unwrap_err();

        assert!(matches!(err, ResolveError::InvalidModelFile(_)), "{err:?}");
    }
}
