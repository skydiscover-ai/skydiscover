(* Tests for I_LCC_star: a normal labeled causal run through the spec's own
   operations, and the general guarantee of the get-guard (every write a read
   depends on, with a label in the reader's set, is in A at the replica, that
   is, applied or covered).

   Client X puts v1 at k1 and then v2 at k2. Reader Y is a different client
   and subscribes to both labels. *)

From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore KVS.I_LCC_star.
Import ListNotations.
Import I_LCC_star.

(* Keep element equality and label membership folded so the tactic can case
   on them or rewrite with the label hypotheses. *)
Global Opaque ctkl_eq_dec Nat.eq_dec mem_label.

Ltac crush :=
  repeat first
    [ progress cbn
    | progress unfold all_applied | progress unfold applied | progress unfold ct_eqb
    | progress unfold mem_ctkl | progress unfold ctkl_eqb
    | progress unfold proj_D_to_k | progress unfold proj_dep_to_k
    | progress unfold proj_D_to_L | progress unfold proj_dep_to_L
    | progress unfold flat_union
    | progress unfold getGuard | progress unfold get | progress unfold getRes
    | progress unfold getReq | progress unfold putGuard | progress unfold put
    | progress unfold putReq | progress unfold rInit | progress unfold cInit
    | match goal with
      | H : ?e = true |- context [?e] => rewrite H
      | |- context [Nat.eq_dec ?a ?b] => destruct (Nat.eq_dec a b); try congruence
      | |- context [Nat.eqb ?a ?b] => destruct (Nat.eqb_spec a b); try congruence
      | |- context [ctkl_eq_dec ?a ?b] => destruct (ctkl_eq_dec a b); try congruence
      | |- context [mem_label ?a ?b] => destruct (mem_label a b)
      end ];
  try reflexivity.

Section NormalRun.

  Variables (X Y : ClientId) (r r2 : ReplicaId) (k1 k2 : Key) (v0 v1 v2 : Val).
  Hypothesis HX : X <> c0.
  Hypothesis HY : Y <> c0.
  Hypothesis HXY : X <> Y.
  Hypothesis Hk : k1 <> k2.
  (* Both writes carry labels that reader Y subscribes to. *)
  Hypothesis HL1 : mem_label (lab v1) (clientLabs Y) = true.
  Hypothesis HL2 : mem_label (lab v2) (clientLabs Y) = true.

  (* X's two puts, built with the spec's own putReq. *)
  Definition put1 := fst (putReq k1 v1 X (cInit X)).
  Definition put2 := fst (putReq k2 v2 X (snd (putReq k1 v1 X (cInit X)))).

  (* Replica r2 applied both puts, in order. *)
  Definition s_both := put k2 v2 put2 X r2 (put k1 v1 put1 X r2 (rInit r2 v0)).

  (* Y reads k2 at r2 and records the answer in its session. *)
  Definition y_req2 := fst (getReq k2 Y (cInit Y)).
  Definition y_after := getRes k2 v2 (snd (fst (get k2 y_req2 Y r2 s_both))) Y (cInit Y).

  (* Normal case: both puts are accepted at r2, in order. *)
  Lemma normal_puts_accepted :
    putGuard k1 v1 put1 X r2 (rInit r2 v0) = true /\
    putGuard k2 v2 put2 X r2 (put k1 v1 put1 X r2 (rInit r2 v0)) = true.
  Proof. unfold put2, put1. split; crush. Qed.

  (* Normal case: Y reads v2 at r2. *)
  Lemma normal_read_k2 :
    getGuard k2 y_req2 Y r2 s_both = true /\
    fst (fst (get k2 y_req2 Y r2 s_both)) = v2.
  Proof. unfold y_req2, s_both, put2, put1. split; crush. Qed.

  (* Normal case: Y then reads v1 at r2. *)
  Lemma normal_read_k1 :
    getGuard k1 (fst (getReq k1 Y y_after)) Y r2 s_both = true /\
    fst (fst (get k1 (fst (getReq k1 Y y_after)) Y r2 s_both)) = v1.
  Proof. unfold y_after, y_req2, s_both, put2, put1. split; crush. Qed.

End NormalRun.

(* General: if the guard passes, every dependency of the stored value that
   carries one of the client's labels, and every dependency of the client at
   k, is in A at this replica (applied or covered). *)
Lemma getGuard_deps_applied :
  forall k p G c r s v c' t' d' A,
    s k = (v, c', t', d', A) ->
    getGuard k (p, G) c r s = true ->
    (forall x, In x (proj_dep_to_L d' (clientLabs c)) -> applied s x = true) /\
    (forall x, In x p -> applied s x = true) /\
    (forall d x, In d G -> In x d -> applied s x = true).
Proof.
  intros k p G c r s v c' t' d' A Hs H.
  unfold getGuard in H. rewrite Hs in H.
  apply andb_prop in H as [H H5].
  apply andb_prop in H as [H3 H4].
  unfold all_applied in *.
  rewrite forallb_forall in H3, H4, H5.
  repeat split.
  - intros x Hx. apply H3, Hx.
  - intros x Hx. apply H4, Hx.
  - intros d x Hd Hx. specialize (H5 d Hd). rewrite forallb_forall in H5. apply H5, Hx.
Qed.

(* A put adds itself and its same-key dependencies to A of its key. *)
Lemma put_adds_self_and_deps :
  forall k v t d c r s,
    In (c, t) (snd (put k v (t, d) c r s k)) /\
    (forall x, In x (proj_dep_to_k d k) -> In (ct_of x) (snd (put k v (t, d) c r s k))).
Proof.
  intros k v t d c r s. unfold put.
  destruct (s k) as [[[[v1 c1] t1] d1] A1].
  destruct (Nat.eq_dec k k) as [_|n]; [|contradiction]. simpl.
  split.
  - left. reflexivity.
  - intros x Hx. right. apply in_or_app. left. apply in_map. exact Hx.
Qed.

(* A only grows: a put keeps every element of A, at every key. *)
Lemma put_keeps_A :
  forall k k' v t d c r s y,
    In y (snd (s k')) -> In y (snd (put k v (t, d) c r s k')).
Proof.
  intros k k' v t d c r s y H. unfold put.
  destruct (s k) as [[[[v1 c1] t1] d1] A1] eqn:E.
  destruct (Nat.eq_dec k k') as [e|n].
  - subst k'. rewrite E in H. simpl in *. right. apply in_or_app. right. exact H.
  - exact H.
Qed.

(* A replica does not apply a put that is already in A. *)
Lemma putGuard_rejects_A :
  forall k v t d c r s,
    putGuard k v (t, d) c r s = true -> ~ In (c, t) (snd (s k)).
Proof.
  intros k v t d c r s H Hin. unfold putGuard in H.
  destruct (s k) as [[[[v1 c1] t1] d1] A1]. simpl in Hin.
  apply andb_prop in H as [_ H2]. apply negb_true_iff in H2.
  assert (existsb (ct_eqb (c, t)) A1 = true) as Hx.
  { apply existsb_exists. exists (c, t). split; [exact Hin|].
    unfold ct_eqb. simpl. rewrite !Nat.eqb_refl. reflexivity. }
  congruence.
Qed.
