//! Private little-endian state codec. Read only into disposable candidates.
//! Fields are positional. Changing their order requires a new payload version.

pub(crate) fn graph_identity(graph: &crate::graph::CsrGraph, out: &mut Vec<u8>) {
    graph.site_count().put(out);
    graph.edges().len().put(out);
    for edge in graph.edges() {
        edge.source.put(out);
        edge.target.put(out);
        u32::from(edge.kind).put(out);
        edge.weight.put(out);
    }
}

pub(crate) trait State {
    fn put(&self, out: &mut Vec<u8>);
    fn read_state(&mut self, input: &mut &[u8]) -> Option<()>;
}

macro_rules! fields {
    ($ty:ty, $($field:ident),+ $(,)?) => {
        impl $crate::capabilities::snapshot::State for $ty {
            fn put(&self, out: &mut Vec<u8>) {
                $(self.$field.put(out);)+
            }
            fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
                $(self.$field.read_state(input)?;)+
                Some(())
            }
        }
    };
}
pub(crate) use fields;

macro_rules! integer {
    ($ty:ty) => {
        impl State for $ty {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend(self.to_le_bytes());
            }
            fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
                let (bytes, rest) = input.split_at_checked(std::mem::size_of::<Self>())?;
                *self = Self::from_le_bytes(bytes.try_into().ok()?);
                *input = rest;
                Some(())
            }
        }
    };
}
integer!(u64);
integer!(u32);
integer!(i32);
integer!(i8);

impl State for usize {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u64).put(out);
    }
    fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
        let mut n = 0u64;
        n.read_state(input)?;
        *self = n.try_into().ok()?;
        Some(())
    }
}
impl State for bool {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
    fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
        let (&value, rest) = input.split_first()?;
        *self = match value {
            0 => false,
            1 => true,
            _ => return None,
        };
        *input = rest;
        Some(())
    }
}
impl State for f64 {
    fn put(&self, out: &mut Vec<u8>) {
        self.to_bits().put(out);
    }
    fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
        let mut bits = 0u64;
        bits.read_state(input)?;
        *self = Self::from_bits(bits);
        self.is_finite().then_some(())
    }
}
impl<T: State> State for [T] {
    fn put(&self, out: &mut Vec<u8>) {
        for item in self {
            item.put(out);
        }
    }
    fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
        for item in self {
            item.read_state(input)?;
        }
        Some(())
    }
}
impl<T: State + Default> State for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        self.as_slice().put(out);
    }
    fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
        let mut n = 0usize;
        n.read_state(input)?;
        self.clear();
        // Never allocate based on an unchecked on-disk length.
        for _ in 0..n {
            let mut item = T::default();
            item.read_state(input)?;
            self.push(item);
        }
        Some(())
    }
}
