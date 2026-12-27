(* I_MW_star.v — Monotonic Writes Specification (starred = abstract).

   This is the abstract MW spec. Sessions track only their own puts as a
   set Set[T x K]. Replicas record, per key, the set of puts already
   applied (Set[C x T]). The put-guard requires that any prior puts the
   session has done are already at the replica.

   ===== Translation table (paper notation -> Coq) =====
   Paper                                                Coq
   ----------------------------------------------------------------------
   T := Nat                                             Timestamp (= nat)
   CState := Set[T x K]                                 list (Timestamp * Key)
   cInit(c) := empty                                    []
   RState := K |-> (V x Set[C x T])                     Key -> (Val * list (ClientId * Timestamp))
   rInit(r, v0) := [k |-> <v0, empty>]                  fun _ => (v0, [])
   GetReqPayload := GetResPayload := Unit               unit
   PutReqPayload := T x Set[T]                          (Timestamp * list Timestamp)

   Helpers:
     p|k  for p : Set[T x K] = { t | <t, k> in p }
     p|c  for p : Set[C x T] = { t | <c, t> in p }

   getReq (_)(_, p) := ret <unit, p>
   getGuard always true
   get (k)(_)(_, _, sigma) := let <v, _> <- sigma(k) in ret <v, unit, sigma>
   getRes (_, _)(_)(_, p) := ret p
   putReq (k, _)(_, p) :=
       let t := |p| + 1, p' := p union {<t, k>} in
       ret <<t, p|k>, p'>
   putGuard (k, _)(<t, p>)(c, _, sigma) :=
       let <_, p'> <- sigma(k) in
       p subset (p'|c)
   put (k, v)(<t, _>)(c, _, sigma) :=
       let <_, p'> <- sigma(k) in
       sigma[k |-> <v, p' union {<c, t>}>] *)

From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore.
Export ListNotations.

Module I_MW_star <: AlgDef.

  (* ===== Data types ===== *)

  Definition CState : Type := list (Timestamp * Key).

  Definition REntry : Type := (Val * list (ClientId * Timestamp))%type.
  Definition RState : Type := Key -> REntry.

  Definition cInit (c : ClientId) : CState := [].

  Definition rInit (r : ReplicaId) (v0 : Val) : RState :=
    fun _k : Key => (v0, @nil (ClientId * Timestamp)).

  Definition GetReqPayload : Type := unit.
  Definition GetResPayload : Type := unit.
  Definition PutReqPayload : Type := (Timestamp * list Timestamp)%type.

  (* ===== Decidable equality on payloads ===== *)

  Definition GetReqPayload_eq_dec : forall (x y : GetReqPayload), {x = y} + {x <> y}.
  Proof. decide equality. Defined.

  Definition GetResPayload_eq_dec : forall (x y : GetResPayload), {x = y} + {x <> y}.
  Proof. decide equality. Defined.

  Definition PutReqPayload_eq_dec : forall (x y : PutReqPayload), {x = y} + {x <> y}.
  Proof.
    intros [t1 p1] [t2 p2].
    destruct (Nat.eq_dec t1 t2);
      [destruct (list_eq_dec Nat.eq_dec p1 p2) |];
      try (left; congruence); right; congruence.
  Defined.

  (* ===== Helpers ===== *)

  (* p|k for p : Set[T x K] = { t | <t, k> in p }.
     Filter on second component matching k, project first. *)
  Definition proj_tk_to_t (p : list (Timestamp * Key)) (k : Key)
      : list Timestamp :=
    map fst (filter (fun e : Timestamp * Key => Nat.eqb (snd e) k) p).

  (* p|c for p : Set[C x T] = { t | <c, t> in p }.
     Filter on first component matching c, project second. *)
  Definition proj_ct_to_t (p : list (ClientId * Timestamp)) (c : ClientId)
      : list Timestamp :=
    map snd (filter (fun e : ClientId * Timestamp => Nat.eqb (fst e) c) p).

  Definition list_subset (p q : list Timestamp) : bool :=
    forallb (fun x => existsb (Nat.eqb x) q) p.

  (* ===== Operations ===== *)

  (*
       getReq (_)(_, p) := ret <unit, p> *)
  Definition getReq (k : Key) (c : ClientId) (sigma : CState)
      : (GetReqPayload * CState) :=
    (tt, sigma).

  (* getGuard always true. *)
  Definition getGuard (k : Key) (p : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : bool :=
    true.

  (*
       get (k)(_)(_, _, sigma) := let <v, _> <- sigma(k) in ret <v, unit, sigma> *)
  Definition get (k : Key) (p : GetReqPayload) (c : ClientId) (r : ReplicaId)
      (s : RState) : (Val * GetResPayload * RState) :=
    let '(v, _) := s k in (v, tt, s).

  (*
       getRes (_, _)(_)(_, p) := ret p *)
  Definition getRes (k : Key) (v : Val) (p : GetResPayload) (c : ClientId)
      (sigma : CState) : CState :=
    sigma.

  (*
       putReq (k, _)(_, p) :=
         let t := |p| + 1
         let p' := p union {<t, k>}
         ret <<t, p|k>, p'>
     IMPORTANT: payload's second slot is `p|k` of the OLD p (not p'). *)
  Definition putReq (k : Key) (v : Val) (c : ClientId) (sigma : CState)
      : (PutReqPayload * CState) :=
    let t := length sigma + 1 in
    let sigma' := (t, k) :: sigma in
    ((t, proj_tk_to_t sigma k), sigma').

  (*
       putGuard (k, _)(<t, p>)(c, _, sigma) :=
         let <_, p'> <- sigma(k) in
         p subset (p'|c) *)
  Definition putGuard (k : Key) (v : Val) (payload : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : bool :=
    let '(_, p) := payload in
    let '(_, p') := s k in
    list_subset p (proj_ct_to_t p' c).

  (*
       put (k, v)(<t, _>)(c, _, sigma) :=
         let <_, p'> <- sigma(k) in
         sigma[k |-> <v, p' union {<c, t>}>] *)
  Definition put (k : Key) (v : Val) (payload : PutReqPayload) (c : ClientId)
      (r : ReplicaId) (s : RState) : RState :=
    let '(t, _) := payload in
    let '(_, p') := s k in
    fun k' : Key =>
      if Nat.eq_dec k k' then (v, (c, t) :: p') else s k'.

End I_MW_star.
