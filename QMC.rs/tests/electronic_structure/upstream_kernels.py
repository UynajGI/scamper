"""Rebuild the external kernel anchors without editing the reference trees."""
from os import environ
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory

ROOT = Path(environ['QMC_REFERENCE_ROOT'])


def source(project, revision):
    repo = ROOT / project
    head = check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if not head.startswith(revision):
        raise ValueError(f'{project} expected {revision}, found {head}')
    print(project, head)
    return repo / 'src'


def check(work, program, expected):
    values = list(map(float, check_output([work / program], cwd=work, text=True).split()))
    print(program, values)
    if len(values) != len(expected) or not all(abs(x-y) < 1e-11 for x, y in zip(values, expected)):
        raise ValueError(f'expected {expected}')


def turbo(work):
    src = source('TurboRVB', '9ac36e6410')
    (work / 'links.f90').write_text('''
module cell
logical :: yes_tilted=.false.
real*8 :: s2r(3,3), car2cry(3,3)
end module
module allio
real*8 :: zmin=1d0, zetar(1)=1d0
end module
program links
implicit none
real*8 :: t_lrdmc, rion(3,1)=0d0, ivic(3,12)=0d0, scale(3)=1d0
integer :: m,i
ivic(1,1)=-0.25d0
ivic(1,7)=-0.6d0
do m=-2,2,4
  do i=1,7,6
    print *,t_lrdmc([.7d0,.2d0,.1d0],1,rion,i,.25d0,ivic,[dble(m),1d0,1d0],scale,.false.)
  end do
end do
end program
''')
    run(['gfortran', 'links.f90', src / 'c_adjoint_forward/t_lrdmc.f90', '-o', 'links'],
        cwd=work, check=True)
    check(work, 'links', [13.22721199341861, .27687632614926222, 9.084457061745919, .82159624413145527])


def diamond(work):
    src = source('QMCPACK', '631bc25b0f')
    (work / 'Configuration.h').write_text('#include <algorithm>\n')
    (work / 'Utilities').mkdir()
    (work / 'Utilities/TimerManager.h').write_text('''
inline int createGlobalTimer(const char*) {return 0;}
struct ScopedTimer { explicit ScopedTimer(int) {} };
''')
    (work / 'diamond.cpp').write_text('''
#include <iostream>
#include "QMCHamiltonians/EwaldRef.h"
using namespace qmcplusplus::ewaldref;
int main() {
  RealMat a(6.7463223,6.7463223,0., 0.,3.37316115,3.37316115, 3.37316115,0.,3.37316115);
  PosArray r{RealVec(0.,0.,0.),RealVec(1.68658058,1.68658058,1.68658058),
             RealVec(3.37316115,3.37316115,0.),RealVec(5.05974173,5.05974173,1.68658058)};
  std::cout.precision(17);
  std::cout << ewaldEnergy(a,r,ChargeArray(4,4.));
}
''')
    run(['g++', '-std=c++20', '-Drestrict=__restrict__', '-I.', '-I', src / 'Containers', '-I', src,
         'diamond.cpp', src / 'QMCHamiltonians/EwaldRef.cpp', '-o', 'diamond'],
        cwd=work, check=True)
    check(work, 'diamond', [-25.55133445263035])


with TemporaryDirectory() as tmp:
    turbo(Path(tmp))
    diamond(Path(tmp))
