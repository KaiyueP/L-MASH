! TC-only, signed spectral unraveling of the cavity amplitude-damping map.
! The ground state is an absorbing sector, not an extra mapping oscillator.
! See docs/tc_lindblad_mash.tex for the conditional expectation identity.
module tc_lindblad
   use types, only: dp, dpc
   use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
   implicit none
contains
   real(dp) function uniform01(state) result(u)
      integer(kind=8), intent(inout) :: state
      state = modulo(48271_8*state, 2147483647_8)
      u = real(state,dp)/2147483647.d0
   end function

   subroutine loss_components(c, rates, h, alpha, matrix, ground_weight)
      complex(dpc), intent(in) :: c(:)
      real(dp), intent(in) :: rates(:), h, alpha
      complex(dpc), intent(out) :: matrix(size(c),size(c))
      real(dp), intent(out) :: ground_weight
      real(dp) :: damping(size(c)), b, trace_exc
      complex(dpc) :: v(size(c))
      integer :: n, m, k, offset
      n = size(c)
      b = (1.d0-alpha)/real(n,dp)
      damping = 1.d0
      offset = n-size(rates)
      ground_weight = 0.d0
      do k=1,size(rates)
         damping(offset+k) = exp(-0.5d0*rates(k)*h)
         ground_weight = ground_weight + (1.d0-damping(offset+k)**2)* &
                         (alpha*abs(c(offset+k))**2+b)
      end do
      trace_exc = 1.d0-ground_weight
      v = damping*c
      do m=1,n
         matrix(:,m) = v*conjg(v(m))
         matrix(m,m) = matrix(m,m) + b/alpha*(damping(m)**2-trace_exc)
      end do
   end subroutine

   subroutine loss_step(qe, pe, rates, h, weight, ground, rng, ierr, deterministic, pg)
      use mash, only: alpha
      real(dp), intent(inout) :: qe(:), pe(:), weight
      real(dp), intent(in) :: rates(:), h
      logical, intent(inout) :: ground
      integer(kind=8), intent(inout) :: rng
      integer, intent(out) :: ierr
      complex(dpc) :: matrix(size(qe),size(qe)), work(max(1,2*size(qe)-1))
      real(dp) :: eigenvalues(size(qe)), rwork(max(1,3*size(qe)-2))
      real(dp) :: r, total, draw, accumulated
      integer :: n, j
      ierr = 0
      if (ground .or. h == 0.d0 .or. all(rates == 0.d0)) return
      n = size(qe)
      call loss_components(cmplx(qe,pe,kind=dpc),rates,h,alpha,matrix,r)
      call zheev('V','U',n,matrix,n,eigenvalues,work,size(work),rwork,ierr)
      if (ierr /= 0) return
      ! The absorbing branch never feeds back into the excited dynamics.
      if (deterministic) then
         pg = pg + weight*r
         if (.not.ieee_is_finite(pg)) then
            ierr = 103
            return
         end if
         r = 0.d0
      end if
      total = sum(abs(eigenvalues))+abs(r)
      if (deterministic .and. total == 0.d0) then
         weight = 0.d0
         ground = .true.
         return
      end if
      if (.not.ieee_is_finite(total) .or. total <= 0.d0) then
         ierr = 101
         return
      end if
      draw = uniform01(rng)*total
      accumulated = abs(r)
      if (draw < accumulated) then
         weight = weight*sign(total,r)
         ground = .true.
         qe = 0.d0
         pe = 0.d0
      else
         do j=1,n
            accumulated = accumulated+abs(eigenvalues(j))
            if (draw < accumulated .or. j == n) then
               if (eigenvalues(j) == 0.d0) then
                  ierr = 102
                  return
               end if
               weight = weight*sign(total,eigenvalues(j))
               qe = real(matrix(:,j),kind=dp)
               pe = aimag(matrix(:,j))
               exit
            end if
         end do
      end if
      if (.not.ieee_is_finite(weight)) ierr = 103
   end subroutine

   subroutine record(q,p,qe,pe,vad,u,a,weight,ground,eg,rep,u0,bt,ead,v0t,moments,rhore,rhoim)
      use pes, only: mass, omega
      use mash, only: alpha
      real(dp), intent(in) :: q(:),p(:),qe(:),pe(:),vad(:),u(:,:),weight,eg,u0(:,:)
      integer, intent(in) :: a
      logical, intent(in) :: ground
      character, intent(in) :: rep
      real(dp), intent(out) :: bt(:),ead,v0t,moments(:),rhore(:,:),rhoim(:,:)
      complex(dpc) :: c(size(qe)), ca(size(qe)), z
      real(dp) :: b, v0, popad(size(qe))
      integer :: n,j,k
      n = size(qe)
      b = (1.d0-alpha)/real(n,dp)
      v0 = 0.5d0*sum(mass*(omega*q)**2)
      bt = 0.d0
      rhore = 0.d0
      rhoim = 0.d0
      if (ground) then
         bt(n+1) = weight
         ead = weight*(eg+v0)
         if (size(rhore,1) == n+1) rhore(n+1,n+1) = weight
      else
         ca = cmplx(matmul(qe,u),matmul(pe,u),kind=dpc)
         popad = alpha*abs(ca)**2+b
         ead = weight*sum(popad*vad)
         select case(rep)
         case('d')
            c = cmplx(qe,pe,kind=dpc)
         case('a')
            c = ca
         case('e')
            c = cmplx(matmul(qe,u0),matmul(pe,u0),kind=dpc)
         end select
         bt(1:n) = weight*(alpha*abs(c)**2+b)
         if (size(rhore,1) == n+1) then
            do k=1,n
               do j=1,n
                  ! Standard density convention rho(j,k)=c(j)*conjg(c(k)).
                  z = weight*alpha*c(j)*conjg(c(k))
                  rhore(j,k) = real(z,kind=dp)
                  rhoim(j,k) = aimag(z)
               end do
               rhore(k,k) = bt(k)
            end do
         end if
      end if
      v0t = weight*v0
      moments(1:n+1) = bt**2
      moments(n+2:n+4) = [weight,abs(weight),weight**2]
   end subroutine

   subroutine run_trajectory(q,p,qe,pe,initial_ground,rates,eg,seed,rep,dt,nt,frozen, &
                             bt,ead,v0t,moments,rhore,rhoim,ierr,deterministic)
      use pes, only: potad,grad_a
      use mash, only: evolve,cstate,step_e,step_q
      real(dp), intent(inout) :: q(:),p(:),qe(:),pe(:)
      logical, intent(in) :: initial_ground,frozen
      logical, intent(in) :: deterministic
      real(dp) :: pg, trace
      real(dp), intent(in) :: rates(:),eg,dt
      integer(kind=8), intent(in) :: seed
      character, intent(in) :: rep
      integer, intent(in) :: nt
      real(dp), intent(out) :: bt(:,:),ead(:),v0t(:),moments(:,:),rhore(:,:,:),rhoim(:,:,:)
      integer, intent(out) :: ierr
      real(dp) :: vad(size(qe)),u(size(qe),size(qe)),dvdq(size(q)),weight
      real(dp) :: u0(size(qe),size(qe)),vtmp(size(qe))
      integer(kind=8) :: rng
      integer :: it,a
      logical :: ground,has_loss
      ierr = 0
      weight = 1.d0
      pg = 0.d0
      ground = initial_ground
      has_loss = any(rates > 0.d0)
      rng = modulo(seed-1_8,2147483646_8)+1_8
      call potad(q,vad,u)
      u0 = u
      if (rep == 'e') call potad(0.d0*q,vtmp,u0)
      a = 1
      if (.not.ground) then
         call cstate(qe,pe,u,a)
         call grad_a(q,u,a,dvdq)
      end if
      do it=1,nt+1
         call record(q,p,qe,pe,vad,u,a,weight,ground,eg,rep,u0,bt(it,:), &
                     ead(it),v0t(it),moments(it,:),rhore(it,:,:),rhoim(it,:,:))
         if (deterministic) then
            bt(it,size(qe)+1) = bt(it,size(qe)+1) + pg
            if (size(rhore,2)==size(qe)+1) rhore(it,size(qe)+1,size(qe)+1) = bt(it,size(qe)+1)
            moments(it,size(qe)+1) = bt(it,size(qe)+1)**2
            trace = weight + pg
            moments(it,size(qe)+2:) = [trace,abs(trace),trace**2]
         end if
         if (it == nt+1) exit
         call loss_step(qe,pe,rates,dt/2.d0,weight,ground,rng,ierr,deterministic,pg)
         if (ierr /= 0) exit
         if (ground) then
            if (.not.frozen) call step_q(q,p,dt)
         else
            ! Reservoir-induced changes select a new force without kinetic rescaling.
            if (has_loss) then
               call cstate(qe,pe,u,a)
               call grad_a(q,u,a,dvdq)
            end if
            if (frozen) then
               call step_e(qe,pe,vad,u,dt)
            else
               call evolve(q,p,qe,pe,vad,u,dvdq,a,dt)
            end if
         end if
         call loss_step(qe,pe,rates,dt/2.d0,weight,ground,rng,ierr,deterministic,pg)
         if (ierr /= 0) exit
         if (.not.all(ieee_is_finite(q)) .or. .not.all(ieee_is_finite(p)) .or. &
             .not.all(ieee_is_finite(qe)) .or. .not.all(ieee_is_finite(pe))) then
            ierr = 104
            exit
         end if
      end do
      if (ierr /= 0) then
         bt=0.d0
         ead=0.d0
         v0t=0.d0
         moments=0.d0
         rhore=0.d0
         rhoim=0.d0
      end if
   end subroutine
end module
