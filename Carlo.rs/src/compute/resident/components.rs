use super::{ComputeContext, ComputeError, InvalidInput, ResidentBackend, ShapeOverflow};

impl ComputeContext {
    /// Undirected components for configuration-major site and edge masks on a shared graph.
    /// Each active vertex gets the smallest vertex in its component; inactive sites get `vertices`.
    pub fn connected_components(
        &self,
        backend: ResidentBackend,
        vertices: usize,
        edges: &[(usize, usize)],
        sites: &[bool],
        bonds: &[bool],
    ) -> Result<Vec<usize>, ComputeError> {
        if vertices == 0 || !sites.len().is_multiple_of(vertices) {
            return Err(InvalidInput("invalid component site mask"));
        }
        let batch = sites.len() / vertices;
        if edges.len().checked_mul(batch).ok_or(ShapeOverflow)? != bonds.len() {
            return Err(InvalidInput("invalid component edge mask"));
        }
        if edges.iter().any(|&(u, v)| u >= vertices || v >= vertices) {
            return Err(InvalidInput("component endpoint out of bounds"));
        }
        if batch == 0 {
            return Ok(Vec::new());
        }
        let _result = self.reserve::<usize>(sites.len())?;
        match backend {
            ResidentBackend::Cpu => {
                let _slices = self.reserve::<&mut [usize]>(batch)?;
                let mut labels = vec![vertices; sites.len()];
                let mut slices: Vec<_> = labels.chunks_exact_mut(vertices).collect();
                self.for_each_mut(&mut slices, |i, row| {
                    let active = &sites[i * vertices..][..vertices];
                    let open = &bonds[i * edges.len()..][..edges.len()];
                    label_row(row, edges, active, open);
                });
                Ok(labels)
            }
            #[cfg(feature = "cuda")]
            ResidentBackend::CudaNative => self.cuda_components(vertices, edges, sites, bonds),
            #[cfg(not(feature = "cuda"))]
            ResidentBackend::CudaNative => {
                Err(ComputeError::Unsupported("resident CUDA requires cuda"))
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_components(
        &self,
        vertices: usize,
        edges: &[(usize, usize)],
        sites: &[bool],
        bonds: &[bool],
    ) -> Result<Vec<usize>, ComputeError> {
        let size = sites.len();
        let input = edges
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(size))
            .and_then(|n| n.checked_add(bonds.len()))
            .ok_or(ShapeOverflow)?;
        let capacity = size
            .checked_mul(2)
            .and_then(|n| input.checked_add(n))
            .ok_or(ShapeOverflow)?;
        let _staging = self.reserve::<f64>(input)?;
        let mut session = self.resident(ResidentBackend::CudaNative, capacity)?;
        let src = session.allocate(input)?;
        let dst = session.allocate(size)?;
        let parents = session.allocate(size)?;
        debug_assert_eq!(parents.offset, dst.offset + size);
        let mut packed = Vec::with_capacity(input);
        for &(u, v) in edges {
            packed.extend([u as f64, v as f64]);
        }
        packed.extend(sites.iter().chain(bonds).map(|&bit| f64::from(bit)));
        session.upload(src, &packed)?;
        drop(packed);
        let super::Arena::Cuda(device) = &mut session.arena else {
            return Err(ComputeError::Unsupported("CUDA session required"));
        };
        device.command(
            b"CCMP",
            [
                dst.offset as u64,
                src.offset as u64,
                0,
                vertices as u64,
                edges.len() as u64,
                (size / vertices) as u64,
                0,
                0,
            ],
            &[],
        )?;
        session.mark_written(dst);
        let mut labels = Vec::with_capacity(size);
        for (i, value) in session.download(dst)?.into_iter().enumerate() {
            let root = value as usize;
            let valid = if sites[i] {
                root <= i % vertices && sites[i - i % vertices + root]
            } else {
                root == vertices
            };
            if !valid || root as f64 != value {
                return Err(ComputeError::Execution(
                    "invalid CUDA component label".into(),
                ));
            }
            labels.push(root);
        }
        Ok(labels)
    }
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn label_row(parent: &mut [usize], edges: &[(usize, usize)], sites: &[bool], bonds: &[bool]) {
    for (i, p) in parent.iter_mut().enumerate() {
        if sites[i] {
            *p = i;
        }
    }
    for (&(a, b), &open) in edges.iter().zip(bonds) {
        if open && sites[a] && sites[b] {
            let u = root(parent, a);
            let v = root(parent, b);
            parent[u.max(v)] = u.min(v);
        }
    }
    for (i, &active) in sites.iter().enumerate() {
        if active {
            parent[i] = root(parent, i);
        }
    }
}
